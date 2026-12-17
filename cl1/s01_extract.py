"""s01_extract - the only module allowed to import the Cortical Labs SDK.

Reads the .h5 recordings, the session registry, the device run history, the
device console listing and design.yaml, and writes the tables every other stage
starts from: events.parquet, stims.parquet, ticks.parquet,
game_events.parquet, motor_regions.parquet, manifest.parquet and
session_meta.json, with diagnostics/registry_all.csv and
diagnostics/attempt_ledger.csv (columns in CODEBOOK.md). Two other entry
points describe launches outside the analysis set (`--time-limited-launches`
and `--lock-characterisation`, at the end of the file).

`import cl` appears only here. No SDK `analyse_*` function and no private SDK
API is called, and the vendor package is not modified (cl-sdk is CC BY-NC 4.0
and is not redistributed). The facts of a recording (electrode map,
durations, timestamp bases, configuration) are read from its file. The
reference and ground electrodes and the scientific constants come from
design.yaml.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

# Layout of the recordings root (read only):
#
#   <h5_root>/
#   └── <folder_utc>/                            # one folder per launch, named
#       │                                        # by its UTC start as in the
#       │                                        # session registry:
#       │                                        # YYYY-MM-DD_HH-MM-SS.mmm+00-00
#       ├── <ts>_<chip>_game.h5                  # earlier timestamp  -> G1
#       ├── <ts>_<chip>_rest.h5                  # middle timestamp   -> REST
#       ├── <ts>_<chip>_game.h5                  # later timestamp    -> G2
#       ├── config.json
#       ├── stdout.log
#       └── stderr.log
#
# <chip> is the id of the CL1 chip. The phase is read from
# application["session_index"] inside each .h5, not from the file name or the
# read order. The configuration used is application["config"] of each .h5:
# config.json is read only for the `timeout_s` of a launch with no .h5 file
# (`_read_config_json_timeout_s`), and the logs are not read.


# Default paths. The stages take no path arguments, so each finds its inputs
# at fixed paths relative to the package. The .h5 root differs between
# machines: it is read at run time from `paths.local.yaml` (not published, see
# `paths.local.yaml.example`), so importing this module does not need that
# file.
_DEFAULT_PATHS_LOCAL_YAML = Path(__file__).resolve().parent / "paths.local.yaml"
_DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent.parent / "session_registry.csv"
_DEFAULT_DEVICE_RUN_HISTORY_PATH = Path(__file__).resolve().parent.parent / "device_run_history.csv"
"""The CL1 device's run history (CODEBOOK.md): the source of
attempt_ledger.csv's `console_status` and `console_duration_s`, and the
evidence of how each launch outside the analysis set ended."""
_DEFAULT_DEVICE_CONSOLE_LISTING_PATH = Path(__file__).resolve().parent.parent / "device_console_listing.csv"
"""The device console's `.h5` count of each launch outside the analysis set
(CODEBOOK.md), the source of attempt_ledger.csv's `n_h5_device`."""
_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ANALYSIS_SCRIPT_PATHS = sorted(
    Path(__file__).resolve().parent.glob("s0[1-9]_*.py")
)
"""The nine pipeline stages s01-s09, whose bytes make up analysis_code_hash."""


@dataclass(frozen=True)
class RawEventTable:
    """The raw `timestamp` and `channel` columns of the SDK's `spikes` or
    `stims` table, copied into memory. Timestamps are as stored (see
    `resolve_timestamps`) and channels are not filtered yet (see
    `_filter_measuring_events`). The waveforms of `spikes` are not used.
    """

    timestamp: Any  # np.ndarray[int64], raw units
    channel: Any  # np.ndarray[uint8]

    def __len__(self) -> int:
        return len(self.timestamp)


def _patch_removed_numpy_aliases_for_cl_sdk(np_module: Any) -> None:
    """Restore the NumPy aliases of the Python builtins (`np.bool`, `np.int`,
    `np.float`, `np.complex`, `np.object`, `np.str`), removed in NumPy 1.24.
    cl-sdk 1.0.0 uses `np.bool` in `cl/__init__.py` and `cl/neurons.py`, so
    `from cl import RecordingView` fails without it. The other five, removed
    in the same release, are restored with it. The aliases name the builtins,
    so restoring them on `numpy` changes no computation, and the vendor
    package is not modified.
    """
    for name, builtin in (
        ("bool", bool),
        ("int", int),
        ("float", float),
        ("complex", complex),
        ("object", object),
        ("str", str),
    ):
        if not hasattr(np_module, name):
            setattr(np_module, name, builtin)


def read_recording(
    path: Path,
) -> tuple[RawEventTable, RawEventTable, list[tuple[int, dict]], dict, list[tuple[int, dict]]]:
    """Read one `.h5` recording with the SDK's `RecordingView`, the only place
    in the package that constructs one. `cl` is imported here, so the rest of
    the package imports and runs its unit tests without the SDK.

    Returns the raw material, with nothing derived:

    - `spikes_raw`, `stims_raw`: `timestamp` and `channel` as stored
    - `ticks_raw`: the `gamestate` data stream as `(raw_timestamp,
      decoded_tick_dict)` pairs in file order (the index is monotonic), each
      dict with the keys `ball_state`, `paddle_state`, `game_state` and
      `stim_map`
    - `attrs`: the root attributes as a `dict`
    - `motor_regions_raw`: the `motor_regions` data stream as
      `(raw_timestamp, decoded_dict)` pairs in file order, each dict with
      `down_region_spikes` and `up_region_spikes` (`{means, sums}`, 8-element
      arrays) and `paddle_action` (`{down_elecs_state, up_elecs_state,
      max_gain, min_gain}`, each `*_elecs_state` a `{value, gain, recovery,
      paddle_tracking, paddle_gain}` dict).

    Raises `ValueError` if `spikes`, `stims` or the `gamestate` or
    `motor_regions` data stream is missing.
    """
    import numpy as np

    _patch_removed_numpy_aliases_for_cl_sdk(np)
    from cl import RecordingView  # the only import of cl in the package

    with RecordingView(str(path)) as rec:
        attrs = dict(rec.attributes)

        if rec.spikes is None:
            raise ValueError(
                f"{path}: recording has no 'spikes' table (every recording "
                "of the campaign has one)."
            )
        if rec.stims is None:
            raise ValueError(
                f"{path}: recording has no 'stims' table (every recording "
                "of the campaign has one)."
            )
        if rec.data_streams is None or "gamestate" not in rec.data_streams:
            raise ValueError(
                f"{path}: recording has no 'gamestate' data stream (every "
                "recording of the campaign has one)."
            )
        if "motor_regions" not in rec.data_streams:
            raise ValueError(
                f"{path}: recording has no 'motor_regions' data stream (every "
                "recording of the campaign has one, alongside 'gamestate')."
            )

        # Copy into memory before the file closes.
        spikes_table = rec.spikes[:]
        spikes_raw = RawEventTable(
            timestamp=np.array(spikes_table["timestamp"], dtype=np.int64, copy=True),
            channel=np.array(spikes_table["channel"], dtype=np.uint8, copy=True),
        )

        stims_table = rec.stims[:]
        stims_raw = RawEventTable(
            timestamp=np.array(stims_table["timestamp"], dtype=np.int64, copy=True),
            channel=np.array(stims_table["channel"], dtype=np.uint8, copy=True),
        )

        # Decode (msgpack, through the SDK's data_streams accessor) and keep
        # every gamestate tick before the file closes.
        ticks_raw = list(rec.data_streams["gamestate"].items())

        # Same for motor_regions: motor_regions.parquet is written from these
        # values, and no later stage can read the .h5 file.
        motor_regions_raw = list(rec.data_streams["motor_regions"].items())

    return spikes_raw, stims_raw, ticks_raw, attrs, motor_regions_raw


@dataclass(frozen=True)
class TableTimestampBase:
    """Whether one table's raw timestamps are relative to `start_timestamp` or
    already absolute, as `_classify_table_timestamps` finds from the data.

    Each table is classified on its own, not from the flag
    `file_format["stim_and_spike_timestamps_relative_to_start"]` or the SDK
    source, which says that a data-stream index is always absolute: on the
    campaign recordings the gamestate index is relative.
    """

    classification: str  # "relative" | "absolute" | "empty"
    offset: int  # start_timestamp if relative, else 0 (unused if empty)


def _classify_table_timestamps(
    *,
    timestamps: Sequence[int],
    duration_frames: int,
    start_timestamp: int,
    end_timestamp: int,
    table_name: str,
) -> TableTimestampBase:
    """Classify one table's raw timestamps as relative or absolute: the
    earliest and latest must fall in exactly one of `[0, duration_frames]`
    and `[start_timestamp, end_timestamp]`, and neither or both raises
    `ValueError`. An empty table (for example `stims` in a REST phase) is
    classified as empty.
    """
    if len(timestamps) == 0:
        return TableTimestampBase(classification="empty", offset=0)

    first_ts = int(min(timestamps))
    last_ts = int(max(timestamps))
    is_relative = 0 <= first_ts and last_ts <= duration_frames
    is_absolute = start_timestamp <= first_ts and last_ts <= end_timestamp

    if is_relative == is_absolute:  # neither holds, or (rarer) both do
        raise ValueError(
            f"{table_name}: raw timestamps [{first_ts}, {last_ts}] do not "
            "reconcile to exactly one of relative [0, "
            f"{duration_frames}] or absolute [{start_timestamp}, "
            f"{end_timestamp}]. Stopping instead of assuming either base."
        )
    if is_relative:
        return TableTimestampBase(classification="relative", offset=start_timestamp)
    return TableTimestampBase(classification="absolute", offset=0)


@dataclass(frozen=True)
class TimestampBase:
    """The timestamp base of each table of one `.h5` recording (`spikes`,
    `stims` and the gamestate and motor_regions indices) and its
    `sampling_frequency`, read from the file rather than assumed to be
    25 kHz. `introspection_asserts` checks that the frequency agrees with
    `duration_frames` and `duration_seconds`.
    """

    sampling_frequency: float
    spikes: TableTimestampBase
    stims: TableTimestampBase
    gamestate_index: TableTimestampBase
    motor_regions: TableTimestampBase

    def to_seconds(self, raw_timestamp: int, *, table: str) -> float:
        """Convert one raw timestamp to float64 seconds with the offset of
        `table`, one of `"spikes"`, `"stims"`, `"gamestate_index"` and
        `"motor_regions"`. `table` has no default, so a caller cannot apply
        another table's offset by mistake. Raises `ValueError` on a table
        classified as empty.
        """
        try:
            base: TableTimestampBase = getattr(self, table)
        except AttributeError as exc:
            raise ValueError(
                f"TimestampBase.to_seconds: unknown table {table!r}; must be "
                "one of 'spikes', 'stims', 'gamestate_index', 'motor_regions'."
            ) from exc
        if base.classification == "empty":
            raise ValueError(
                f"TimestampBase.to_seconds: table {table!r} reconciled as "
                "empty (zero raw timestamps) - there is nothing to convert."
            )
        return (float(raw_timestamp) + base.offset) / self.sampling_frequency


def resolve_timestamps(
    attrs: dict,
    *,
    spikes_timestamps: Sequence[int],
    stims_timestamps: Sequence[int],
    gamestate_timestamps: Sequence[int],
    motor_regions_timestamps: Sequence[int],
) -> TimestampBase:
    """Classify the timestamps of `spikes`, `stims` and the gamestate and
    motor_regions indices, each on its own range, and return the
    `TimestampBase` that converts them to seconds. Reads
    `sampling_frequency`, `duration_frames`, `start_timestamp` and
    `end_timestamp` from `attrs` and raises `KeyError` if one is missing.
    The relative-timestamp flag of `file_format` is not used (see
    `TableTimestampBase`), only recorded in session_meta.json.
    """
    try:
        sampling_frequency = attrs["sampling_frequency"]
    except KeyError as exc:
        raise KeyError(
            "attrs['sampling_frequency'] is missing: the sampling frequency "
            "must be read from the recording, never assumed."
        ) from exc
    if not isinstance(sampling_frequency, (int, float)) or sampling_frequency <= 0:
        raise ValueError(
            f"attrs['sampling_frequency'] = {sampling_frequency!r} must be a "
            "positive number."
        )

    try:
        duration_frames = attrs["duration_frames"]
        start_timestamp = attrs["start_timestamp"]
        end_timestamp = attrs["end_timestamp"]
    except KeyError as exc:
        raise KeyError(
            "attrs['duration_frames']/['start_timestamp']/['end_timestamp'] "
            "is missing; all three are required for the per-table "
            "timestamp reconciliation."
        ) from exc

    common = dict(
        duration_frames=int(duration_frames),
        start_timestamp=int(start_timestamp),
        end_timestamp=int(end_timestamp),
    )
    return TimestampBase(
        sampling_frequency=float(sampling_frequency),
        spikes=_classify_table_timestamps(timestamps=spikes_timestamps, table_name="spikes", **common),
        stims=_classify_table_timestamps(timestamps=stims_timestamps, table_name="stims", **common),
        gamestate_index=_classify_table_timestamps(
            timestamps=gamestate_timestamps, table_name="data_stream/gamestate/index", **common
        ),
        motor_regions=_classify_table_timestamps(
            timestamps=motor_regions_timestamps, table_name="data_stream/motor_regions/index", **common
        ),
    )


_PHASE_BY_SESSION_INDEX = {0: "G1", 1: "REST", 2: "G2"}
"""The phase of each `application["session_index"]`, the only source of phase
identity (not the file name or the read order)."""


def phase_identity(attrs: dict) -> str:
    """The phase label (G1, REST, G2) of `application["session_index"]`.
    Raises `KeyError` if the index is missing and `ValueError` if it is not
    0, 1 or 2.
    """
    try:
        application = attrs["application"]
        session_index = application["session_index"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            "attrs['application']['session_index'] is missing. It is the only "
            "source of phase identity, so there is no fallback (never the "
            "file name, never the read order)."
        ) from exc

    try:
        return _PHASE_BY_SESSION_INDEX[session_index]
    except KeyError as exc:
        raise ValueError(
            f"application['session_index'] = {session_index!r} is not one of "
            f"{sorted(_PHASE_BY_SESSION_INDEX)} (0=G1, 1=REST, 2=G2)."
        ) from exc


_SESSION_PLAN_LABEL_BY_PHASE = {"G1": "game", "REST": "rest", "G2": "game"}
"""The `session_plan` label expected at each phase."""


def _assert_session_plan_coherent(attrs: dict, *, session_index: int, phase: str) -> list:
    """Check that the entry of `application["config"]["session_plan"]` at
    `session_index` names the kind of `phase` ("game" or "rest"), and return
    the plan. A cross-check only: `session_index` stays the source of phase
    identity. Raises `KeyError` if the plan is missing and `AssertionError`
    on a mismatch.
    """
    try:
        session_plan = attrs["application"]["config"]["session_plan"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            "attrs['application']['config']['session_plan'] is missing; every "
            "recording of the campaign has it, and it is a required phase "
            "cross-check."
        ) from exc

    try:
        actual_label = session_plan[session_index]
    except (IndexError, TypeError) as exc:
        raise AssertionError(
            f"application['config']['session_plan'] = {session_plan!r} has "
            f"no entry at session_index={session_index!r}."
        ) from exc

    expected_label = _SESSION_PLAN_LABEL_BY_PHASE[phase]
    if actual_label != expected_label:
        raise AssertionError(
            f"application['config']['session_plan'][{session_index}] = "
            f"{actual_label!r}, expected {expected_label!r} for phase "
            f"{phase!r}: the session plan must agree with session_index."
        )
    return session_plan


@dataclass(frozen=True)
class GamestateTick:
    """One `gamestate` data-stream entry, with the fields the package keeps
    and the key names already resolved by `introspection_asserts` (see
    `_build_gamestate_ticks`).
    """

    timestamp_s: float
    game_state: str
    ball_y: float
    paddle_y_raw: float
    """The raw paddle_state y-position: the lower edge of the paddle (+y is
    up, design.yaml `motor.sign_convention`), not its centre."""
    paddle_centre_y: float
    """`paddle_y_raw + height_px / 2`."""
    paddle_y_vel_px_per_frame: float
    """Raw `paddle_state.y_vel_px_per_frame`, kept as provenance and not used
    for a motor metric (design.yaml `motor.forbidden_source`, explained in
    s07_paddle_diagnostics)."""
    expected_hit_pos_y_px: float
    """Raw `ball_state.expected_hit_pos_y_px`, kept so that the interception
    error can be computed later without a second extraction."""


@dataclass(frozen=True)
class GameEvent:
    """One HIT or MISS game event: a gamestate transition, not a tick."""

    timestamp_s: float
    kind: str  # "HIT" or "MISS"
    ball_y: float
    paddle_y_raw: float
    paddle_centre_y: float
    expected_hit_pos_y_px: float
    """The ball's expected interception y at the moment of the transition."""


@dataclass(frozen=True)
class MotorRegionsTick:
    """One `motor_regions` data-stream entry, flattened, with its timestamp in
    seconds: a row of `motor_regions.parquet` (raw shape in
    `read_recording`). `paddle_action_{down,up}_value` is the decoded command
    before clipping, which s07 reads (design.yaml `motor.command_rule`). The
    spike sums and means of the two regions are kept as provenance, since no
    later stage reads the `.h5` file.
    """

    timestamp_s: float
    down_region_spikes_sums: list[float]
    down_region_spikes_means: list[float]
    up_region_spikes_sums: list[float]
    up_region_spikes_means: list[float]
    paddle_action_down_value: float
    paddle_action_down_gain: float
    paddle_action_down_recovery: float
    paddle_action_down_paddle_tracking: float
    paddle_action_down_paddle_gain: float
    paddle_action_up_value: float
    paddle_action_up_gain: float
    paddle_action_up_recovery: float
    paddle_action_up_paddle_tracking: float
    paddle_action_up_paddle_gain: float
    paddle_action_max_gain: float
    paddle_action_min_gain: float


@dataclass(frozen=True)
class PhaseTables:
    """The rows of one `.h5` file in the five per-phase tables, with the
    identity columns that tell the files apart once `write_outputs`
    concatenates them. `events` holds the measuring electrodes only and
    `stims` one timestamp per stimulus (`_stim_event_timestamps`), both in
    seconds.
    """

    folder_utc: str
    measure_id: str | None
    phase: str
    phase_ordinal: int
    """The recording's `application["session_index"]` (0, 1, 2). It is not
    named `session_index` because a `groupby("session_index")` would then
    group by phase instead of session without an error. The session axis is
    `session_order` of manifest.parquet."""
    physical_execution_id: Any
    events: list[tuple[float, int]]  # (timestamp_s, channel)
    stims: list[float]  # timestamp_s, sorted unique
    ticks: list[GamestateTick]
    game_events: list[GameEvent]
    motor_regions: list[MotorRegionsTick]


_GAME_EVENT_KIND_BY_STATE = {
    "BALL_HIT_PADDLE": "HIT",
    "BALL_MISS": "MISS",
}
"""The game events: transitions into these two `game_state` values. A
transition into another value (for example PAUSED or POST_GAME) is not an
event."""


def extract_game_events(ticks: Sequence[GamestateTick]) -> list[GameEvent]:
    """HIT and MISS events, as transitions of `game_state` between
    consecutive ticks, which must be in timestamp order (the data-stream
    index is monotonic):

        for k in 1..len(ticks)-1:
            if ticks[k].state != ticks[k-1].state and ticks[k].state in
               {BALL_HIT_PADDLE, BALL_MISS}:
                record {t, kind: HIT|MISS, ball_y, paddle_y_raw,
                        paddle_centre_y, expected_hit_pos_y_px}

    Counting transitions instead of ticks makes the count independent of how
    many ticks a state lasts (tests/test_s01_extract.py).
    """
    events: list[GameEvent] = []
    for previous, current in zip(ticks, ticks[1:]):
        if current.game_state == previous.game_state:
            continue
        kind = _GAME_EVENT_KIND_BY_STATE.get(current.game_state)
        if kind is None:
            continue
        events.append(
            GameEvent(
                timestamp_s=current.timestamp_s,
                kind=kind,
                ball_y=current.ball_y,
                paddle_y_raw=current.paddle_y_raw,
                paddle_centre_y=current.paddle_centre_y,
                expected_hit_pos_y_px=current.expected_hit_pos_y_px,
            )
        )
    return events


# Candidate key names of the y-position inside a decoded ball_state or
# paddle_state dict. The campaign recordings use "y_px" in both. The other
# names cover a recording configured differently, and no match or several
# stop the run (`_resolve_position_key`).
#
# The paddle's y-position ranges over 0..225 with height_px=225 on a 450 px
# field, so it is the lower edge of the paddle (+y is up), not its centre,
# which would lie in [112.5, 337.5]. `_build_gamestate_ticks` derives
# `paddle_centre_y = paddle_y_raw + height_px / 2`.
_Y_POSITION_KEY_CANDIDATES = ("y_px", "y", "pos_y", "position_y", "y_position")
_PADDLE_HEIGHT_KEY_CANDIDATES = ("height_px", "height", "h_px")

# ball_state carries `expected_hit_pos_y_px` and paddle_state carries
# `y_vel_px_per_frame` under these exact names; the other candidates are
# there for the same reason as above.
_EXPECTED_HIT_POS_KEY_CANDIDATES = ("expected_hit_pos_y_px", "expected_hit_pos_y", "hit_pos_y_px")
_PADDLE_Y_VEL_KEY_CANDIDATES = ("y_vel_px_per_frame", "y_vel", "vel_y_px_per_frame", "y_velocity_px_per_frame")


def _resolve_position_key(state: dict, *, state_name: str) -> str:
    """The one key of a decoded ball_state or paddle_state dict that holds the
    y-position. Raises `RuntimeError`, with the candidates and the observed
    keys, if no candidate or several are present.
    """
    matches = [key for key in _Y_POSITION_KEY_CANDIDATES if key in state]
    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely resolve the y-position key inside "
            f"{state_name}. "
            f"Candidates tried: {_Y_POSITION_KEY_CANDIDATES}; matches found: "
            f"{matches}; observed {state_name} keys: {sorted(state)}. Resolve "
            "it against the recording and extend _Y_POSITION_KEY_CANDIDATES; "
            "the key is never guessed."
        )
    return matches[0]


def _resolve_paddle_height_key(paddle_state: dict) -> str:
    """Find the single key of a decoded paddle_state dict that holds the
    paddle height in px, needed for `paddle_centre_y = paddle_y_raw +
    height_px / 2`. Stops on zero or several matches, like
    `_resolve_position_key`."""
    matches = [key for key in _PADDLE_HEIGHT_KEY_CANDIDATES if key in paddle_state]
    if len(matches) != 1:
        raise RuntimeError(
            "Could not uniquely resolve the paddle height key inside "
            "paddle_state. "
            f"Candidates tried: {_PADDLE_HEIGHT_KEY_CANDIDATES}; matches "
            f"found: {matches}; observed paddle_state keys: "
            f"{sorted(paddle_state)}. Resolve it against the recording and "
            "extend _PADDLE_HEIGHT_KEY_CANDIDATES; the key is never guessed."
        )
    return matches[0]


def _resolve_expected_hit_pos_key(ball_state: dict) -> str:
    """Find the single key of a decoded ball_state dict that holds the
    expected interception y-position. Stops on zero or several matches, like
    `_resolve_position_key`."""
    matches = [key for key in _EXPECTED_HIT_POS_KEY_CANDIDATES if key in ball_state]
    if len(matches) != 1:
        raise RuntimeError(
            "Could not uniquely resolve the expected-hit-position key "
            "inside ball_state. Candidates tried: "
            f"{_EXPECTED_HIT_POS_KEY_CANDIDATES}; matches found: {matches}; "
            f"observed ball_state keys: {sorted(ball_state)}. Resolve it "
            "against the recording and extend "
            "_EXPECTED_HIT_POS_KEY_CANDIDATES; the key is never guessed."
        )
    return matches[0]


def _resolve_paddle_y_vel_key(paddle_state: dict) -> str:
    """Find the single key of a decoded paddle_state dict that holds the raw
    paddle y-velocity in px per frame, kept as provenance only (design.yaml
    `motor.forbidden_source`). Stops on zero or several matches, like
    `_resolve_position_key`."""
    matches = [key for key in _PADDLE_Y_VEL_KEY_CANDIDATES if key in paddle_state]
    if len(matches) != 1:
        raise RuntimeError(
            "Could not uniquely resolve the paddle y-velocity key inside "
            f"paddle_state. Candidates tried: {_PADDLE_Y_VEL_KEY_CANDIDATES}; "
            f"matches found: {matches}; observed paddle_state keys: "
            f"{sorted(paddle_state)}. Resolve it against the recording and "
            "extend _PADDLE_Y_VEL_KEY_CANDIDATES; the key is never guessed."
        )
    return matches[0]


def _resolve_position_keys(tick: dict) -> dict:
    """Resolve the key names of ball_y, paddle_y_raw, the paddle height, the
    expected hit position and the paddle y-velocity from one decoded
    gamestate tick."""
    ball_state = tick.get("ball_state")
    paddle_state = tick.get("paddle_state")
    if not isinstance(ball_state, dict):
        raise RuntimeError(
            f"tick['ball_state'] is not a dict: {ball_state!r}."
        )
    if not isinstance(paddle_state, dict):
        raise RuntimeError(
            f"tick['paddle_state'] is not a dict: {paddle_state!r}."
        )
    return {
        "ball_y_key": _resolve_position_key(ball_state, state_name="ball_state"),
        "paddle_y_raw_key": _resolve_position_key(paddle_state, state_name="paddle_state"),
        "paddle_height_key": _resolve_paddle_height_key(paddle_state),
        "expected_hit_pos_key": _resolve_expected_hit_pos_key(ball_state),
        "paddle_y_vel_key": _resolve_paddle_y_vel_key(paddle_state),
    }


# The reference and ground electrodes are not named in a recording's
# `attrs["application"]`. Its `down_electrodes`, `up_electrodes` and
# `sensory_electrodes` are the motor-decoding and feedback map, a different
# electrode set, which can include ground electrodes and is not checked
# against them.
#
# Their indices come from the geometry of the "common" MEA layout in cl-sdk
# 1.0.0, `cl/analysis/_metrics/_mea_layout.py` (`_COMMON_MEA_LAYOUT`,
# `_COMMON_GROUND_CHANNELS`, `_COMMON_REFERENCE_CHANNELS`), read but not
# imported, since private SDK API is not called. The four ground electrodes
# [0, 7, 56, 63] are the corners of its 8x8 grid. The indices are declared in
# design.yaml `neural.channels.reference_channels` and `ground_channels`, and
# `_resolve_channel_partition` checks them against the layout the recording
# declares and against `measuring_ids`.


def _resolve_channel_partition(attrs: dict, *, expected_channels: dict) -> dict:
    """Check that the recording has 64 channels in the "common" layout and
    that `0..63` minus the reference and ground electrodes of
    `expected_channels` (design.yaml `neural.channels`) equals
    `measuring_ids`, and return the three sorted lists. The measuring set is
    compared by identity, not by count, so a wrong list stops here. Raises
    `AssertionError`, `RuntimeError` or `KeyError` when a check fails.
    """
    channel_count = attrs.get("channel_count")
    if channel_count != 64:
        raise AssertionError(
            f"attrs['channel_count'] = {channel_count!r}, expected 64."
        )

    application = attrs.get("application")
    if not isinstance(application, dict):
        raise RuntimeError(
            f"attrs['application'] is not a dict: {application!r}."
        )

    layout = application.get("layout")
    if layout != "common":
        raise RuntimeError(
            f"attrs['application']['layout'] = {layout!r}, expected 'common'. "
            "The reference and ground electrodes in design.yaml "
            "neural.channels.reference_channels/ground_channels are known "
            "only for the 'common' layout, the only one in the campaign; a "
            f"{layout!r}-layout file needs its own geometry before it can be "
            "processed."
        )

    try:
        reference = set(expected_channels["reference_channels"])
        ground = set(expected_channels["ground_channels"])
    except KeyError as exc:
        raise KeyError(
            "design.yaml neural.channels must provide 'reference_channels' "
            "and 'ground_channels' as explicit index lists, not counts."
        ) from exc

    out_of_range = {c for c in reference | ground if not (0 <= c < channel_count)}
    if out_of_range:
        raise AssertionError(
            f"design.yaml neural.channels reference_channels/ground_channels "
            f"contain out-of-range indices for channel_count={channel_count}: "
            f"{sorted(out_of_range)}."
        )
    if reference & ground:
        raise AssertionError(
            f"Reference and ground channel lists overlap: {sorted(reference & ground)} "
            "(they must partition 0..63 together with the measuring electrodes)."
        )

    try:
        expected_measuring = set(expected_channels["measuring_ids"])
    except KeyError as exc:
        raise KeyError(
            "design.yaml neural.channels must provide 'measuring_ids' as an "
            "explicit ID list, not a count."
        ) from exc

    measuring = set(range(channel_count)) - reference - ground
    if measuring != expected_measuring:
        raise AssertionError(
            f"Resolved measuring channel set {sorted(measuring)} (0.."
            f"{channel_count - 1} minus reference {sorted(reference)} minus "
            f"ground {sorted(ground)}) does not match design.yaml "
            f"neural.channels.measuring_ids {sorted(expected_measuring)}: "
            f"missing {sorted(expected_measuring - measuring)}, unexpected "
            f"{sorted(measuring - expected_measuring)}. The list is checked "
            "by identity, never by count alone."
        )

    return {
        "measuring": sorted(measuring),
        "reference": sorted(reference),
        "ground": sorted(ground),
    }


def _resolve_execution_identity(attrs: dict) -> dict:
    """Find `physical_execution_id` and `retry_of` in the root attributes,
    then in `application`, and return them with their provenance. When
    neither has them, the provenance is `registry_required`, an expected
    case: `_process_one_file` then takes the folder name as
    `physical_execution_id`.
    """
    application = attrs.get("application")
    if not isinstance(application, dict):
        application = {}

    for provenance, source in (("root_attrs", attrs), ("application", application)):
        if "physical_execution_id" in source:
            return {
                "physical_execution_id": source["physical_execution_id"],
                "retry_of": source.get("retry_of"),
                "provenance": provenance,
            }

    return {
        "physical_execution_id": None,
        "retry_of": None,
        "provenance": "registry_required",
    }


def _assert_timestamp_units(attrs: dict, *, rtol: float = 1e-6) -> dict:
    """Check that `duration_frames / sampling_frequency` equals
    `duration_seconds` within `rtol`, which lets `TimestampBase.to_seconds`
    divide raw timestamps by `sampling_frequency`. `rtol` is an integrity
    tolerance, not a scientific constant: the two agree to machine precision
    when they come from the same frame clock. Raises `AssertionError` when
    the check fails.
    """
    sampling_frequency = attrs["sampling_frequency"]
    duration_frames = attrs["duration_frames"]
    duration_seconds = attrs["duration_seconds"]

    predicted_seconds = duration_frames / sampling_frequency
    if duration_seconds == 0:
        relative_error = float("inf") if predicted_seconds != 0 else 0.0
    else:
        relative_error = abs(predicted_seconds - duration_seconds) / abs(duration_seconds)

    if relative_error > rtol:
        raise AssertionError(
            "Timestamp-unit consistency check failed: "
            f"duration_frames / sampling_frequency = {predicted_seconds!r} but "
            f"attrs['duration_seconds'] = {duration_seconds!r} "
            f"(relative error {relative_error:.3e} > rtol {rtol:.0e}). "
            "Timestamps are not frame counts at sampling_frequency in this "
            "file, so they cannot be converted to seconds."
        )

    return {
        "units": "frames_at_sampling_frequency",
        "sampling_frequency": sampling_frequency,
        "relative_error": relative_error,
    }


def introspection_asserts(
    attrs: dict,
    ticks_raw: Sequence[tuple[int, dict]],
    *,
    expected_channels: dict,
) -> dict:
    """Resolve and check four facts of one recording, from what
    `read_recording` returns:

    1. the keys of ball_y, paddle_y_raw, the paddle height, the expected hit
       position and the paddle y-velocity (`ball_y_key`, `paddle_y_raw_key`,
       `paddle_height_key`, `expected_hit_pos_key`, `paddle_y_vel_key`),
       from `ticks_raw[0]` (`_resolve_position_keys`)
    2. the partition of electrodes 0..63 into measuring, reference and
       ground (`_resolve_channel_partition`, against design.yaml
       `neural.channels`)
    3. where physical_execution_id and retry_of come from
       (`_resolve_execution_identity`)
    4. the timestamp units (`_assert_timestamp_units`).

    Returns them as a dict, kept under `introspection_asserts` in the file's
    session_meta.json entry. Raises `ValueError` if `ticks_raw` is empty.
    """
    if not ticks_raw:
        raise ValueError(
            "ticks_raw is empty; cannot resolve the ball_state/paddle_state "
            "keys from zero gamestate ticks."
        )
    _, first_tick = ticks_raw[0]

    position_keys = _resolve_position_keys(first_tick)
    channels = _resolve_channel_partition(attrs, expected_channels=expected_channels)
    execution_identity = _resolve_execution_identity(attrs)
    timestamp_units = _assert_timestamp_units(attrs)

    return {
        "ball_y_key": position_keys["ball_y_key"],
        "paddle_y_raw_key": position_keys["paddle_y_raw_key"],
        "paddle_height_key": position_keys["paddle_height_key"],
        "expected_hit_pos_key": position_keys["expected_hit_pos_key"],
        "paddle_y_vel_key": position_keys["paddle_y_vel_key"],
        "channels": channels,
        "execution_identity": execution_identity,
        "timestamp_units": timestamp_units,
    }


# build_manifest: the session registry, manifest.parquet and the campaign
# tables (columns in CODEBOOK.md).
#
# (a) A registry row's level is analysis, not_analysed, extension or
#     blank. `_validate_registry` checks the counts against design.yaml
#     `corpus.sessions` and `corpus.failed_runs`, and `build_manifest` the
#     number of rows against `corpus.registry_rows`.
#
# (b) `max_game_time_s` and `timeout_s` are not design constants: they are
#     read from each file's `application["config"]`
#     (`_extract_max_game_time_and_timeout_s`). The config-identity assert
#     checks that `max_game_time_s` is the same in all analysis files.
#     `timeout_s`, the run-time limit, may change between sessions: it must
#     be the same in the three files of a session, and the ledger reports it.
#
# (c) The reference and ground electrodes are not in the `.h5` files (see
#     the comment above `_resolve_channel_partition`).
#
# (d) `detector_version` is `attrs["git_tag"]`, read from each file. It must
#     be the same in all analysis files, and `build_manifest` returns it as
#     `"detector_version"`.

REGISTRY_COLUMNS = (
    "folder_utc",
    "measure_id",
    "level",
    "attempt_outcome",
    "note",
)

_VALID_LEVELS = {"analysis", "not_analysed", "extension"}
"""The values of the registry's level column. A blank cell means not
resolved and is never treated as one of these."""

_VALID_ATTEMPT_OUTCOMES = _VALID_LEVELS | {"failed"}
"""The values of the registry's `attempt_outcome` column: the level, or
`failed` for a hard timeout (CODEBOOK.md). The registry gives the value, and
no function here derives it."""


@dataclass(frozen=True)
class RegistryRow:
    """One row of the session registry, with `None` for a blank cell. Every
    field but `folder_utc` may be blank.
    """

    folder_utc: str
    measure_id: str | None
    level: str | None
    """One of `_VALID_LEVELS` (see CODEBOOK.md)."""
    attempt_outcome: str | None
    """One of `_VALID_ATTEMPT_OUTCOMES`, given also for a folder with no `.h5`
    file. Not derived from the note."""
    note: str | None
    """Free-text note. No classification in this module reads it."""


def _read_registry(path: Path) -> list[RegistryRow]:
    """Parse the session registry.

    Raises `ValueError` if the header differs from `REGISTRY_COLUMNS` or if
    a `folder_utc` repeats (the registry is keyed by folder).
    """
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or tuple(reader.fieldnames) != REGISTRY_COLUMNS:
            raise ValueError(
                f"{path}: header {reader.fieldnames!r} does not match the "
                f"session registry columns {REGISTRY_COLUMNS!r}."
            )

        def _clean(raw: dict, key: str) -> str | None:
            value = (raw.get(key) or "").strip()
            return value or None

        rows: list[RegistryRow] = []
        seen_folders: set[str] = set()
        for raw in reader:
            folder_utc = (raw.get("folder_utc") or "").strip()
            if not folder_utc:
                continue  # blank trailing line
            if folder_utc in seen_folders:
                raise ValueError(
                    f"{path}: duplicate folder_utc {folder_utc!r} - the "
                    "registry must be keyed uniquely by folder."
                )
            seen_folders.add(folder_utc)

            rows.append(
                RegistryRow(
                    folder_utc=folder_utc,
                    measure_id=_clean(raw, "measure_id"),
                    level=_clean(raw, "level"),
                    attempt_outcome=_clean(raw, "attempt_outcome"),
                    note=_clean(raw, "note"),
                )
            )
    return rows


def _validate_registry(rows: Sequence[RegistryRow], *, corpus_spec: dict) -> list[str]:
    """Check the session registry against design.yaml `corpus`. Raises
    `ValueError` when a level or an `attempt_outcome` is not a valid value,
    or when the number of analysis rows or of `failed` rows differs from
    `corpus.sessions` or `corpus.failed_runs`. Returns a warning when a level
    is blank. `build_manifest` checks the number of rows.
    """
    warnings: list[str] = []

    invalid = [r for r in rows if r.level is not None and r.level not in _VALID_LEVELS]
    if invalid:
        raise ValueError(
            "Registry rows with a level outside "
            f"{sorted(_VALID_LEVELS)}: "
            f"{[(r.folder_utc, r.level) for r in invalid]}."
        )

    counts: dict[str, int] = {}
    for r in rows:
        key = r.level if r.level is not None else "<unresolved>"
        counts[key] = counts.get(key, 0) + 1

    n_analysis = counts.get("analysis", 0)
    if n_analysis != corpus_spec["sessions"]:
        raise ValueError(
            f"Registry has {n_analysis} analysis rows, expected "
            f"corpus_spec['sessions'] = {corpus_spec['sessions']} "
            "(design.yaml corpus.sessions). The manifest cannot be built "
            "with a different analysis set."
        )

    n_unresolved = counts.get("<unresolved>", 0)
    if n_unresolved:
        warnings.append(
            f"{n_unresolved} registry row(s) have a blank level. The note "
            "is not an input, so any of these folders present in `paths` "
            "stops `build_manifest` instead of being guessed."
        )

    invalid_outcome = [
        r for r in rows if r.attempt_outcome is not None and r.attempt_outcome not in _VALID_ATTEMPT_OUTCOMES
    ]
    if invalid_outcome:
        raise ValueError(
            "Registry rows with an `attempt_outcome` value outside "
            f"{sorted(_VALID_ATTEMPT_OUTCOMES)}: "
            f"{[(r.folder_utc, r.attempt_outcome) for r in invalid_outcome]}."
        )

    # Counted on the registry, not on the files read, so that a folder with
    # no `.h5` file still counts.
    n_failed = sum(1 for r in rows if r.attempt_outcome == "failed")
    if n_failed != corpus_spec["failed_runs"]:
        raise ValueError(
            f"Registry has {n_failed} `attempt_outcome == 'failed'` "
            f"row(s), expected corpus_spec['failed_runs'] = "
            f"{corpus_spec['failed_runs']} (design.yaml corpus.failed_runs). "
            "Correct the registry's `attempt_outcome` column, or design.yaml "
            "`corpus.failed_runs`, against what the .h5 files show."
        )

    return warnings


def _folder_utc_from_path(path: Path) -> str:
    """Return the `folder_utc` of a `.h5` file: the name of its parent
    directory (one folder per launch, see the layout at the top of this
    module)."""
    return path.parent.name


# device_run_history.csv: the device's run history

_DEVICE_RUN_HISTORY_COLUMNS = (
    "start_cest", "end_cest", "start_utc", "end_utc", "duration", "status", "app", "config",
)


@dataclass(frozen=True)
class DeviceRunHistoryRow:
    """One row of `device_run_history.csv` (CODEBOOK.md), raw fields only,
    without the CEST times."""

    start_utc: str
    """`"YYYY-MM-DD HH:MM"`, the device's own minute-precision format, kept
    as a string (see `_folder_utc_minute_key`)."""
    end_utc: str
    duration_raw: str
    """`"2h 16m"`, `"45m"` or `"N/A"`; parsed by `_parse_console_duration_s`."""
    status: str
    """`"Completed"` | `"Failed"` | `"Timed out"` | `"Cancelled"`."""
    app: str
    config: str


def _read_device_run_history(path: Path) -> list[DeviceRunHistoryRow]:
    """Parse `device_run_history.csv`. Raises `ValueError` if the header
    differs from `_DEVICE_RUN_HISTORY_COLUMNS`."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or tuple(reader.fieldnames) != _DEVICE_RUN_HISTORY_COLUMNS:
            raise ValueError(
                f"{path}: header {reader.fieldnames!r} does not match the "
                f"expected device run history contract {_DEVICE_RUN_HISTORY_COLUMNS!r}."
            )
        rows: list[DeviceRunHistoryRow] = []
        for raw in reader:
            start_utc = (raw.get("start_utc") or "").strip()
            if not start_utc:
                continue  # a cancelled launch with no start time never created a folder
            rows.append(
                DeviceRunHistoryRow(
                    start_utc=start_utc,
                    end_utc=(raw.get("end_utc") or "").strip(),
                    duration_raw=(raw.get("duration") or "").strip(),
                    status=(raw.get("status") or "").strip(),
                    app=(raw.get("app") or "").strip(),
                    config=(raw.get("config") or "").strip(),
                )
            )
    return rows


def _parse_console_duration_s(raw: str) -> float | None:
    """The run history's `duration` (`"2h 16m"`, `"45m"`) in seconds, or
    `None` for `"N/A"`. Raises `ValueError` on any other format."""
    if raw == "N/A":
        return None
    m = re.fullmatch(r"(?:(\d+)h )?(\d+)m", raw)
    if not m:
        raise ValueError(f"Unrecognized device run history duration format: {raw!r}.")
    hours = int(m.group(1)) if m.group(1) else 0
    minutes = int(m.group(2))
    return float(hours * 3600 + minutes * 60)


def _folder_utc_minute_key(folder_utc: str) -> str:
    """`"YYYY-MM-DD_HH-MM-SS.mmm+00-00"` -> `"YYYY-MM-DD HH:MM"`, the
    minute-precision format of the run history's `start_utc`. String
    slicing only: the two formats differ only in the separators."""
    return f"{folder_utc[:10]} {folder_utc[11:13]}:{folder_utc[14:16]}"


_DEVICE_CONSOLE_LISTING_COLUMNS = (
    "folder_utc", "console_status", "console_duration", "registry_level",
    "registry_attempt_outcome", "timeout_s", "n_h5_on_device", "phase_durations",
)


def _read_n_h5_device(path: Path) -> dict[str, int]:
    """The number of `.h5` files the device console listed for each launch
    outside the analysis set, by folder, from `device_console_listing.csv`:
    attempt_ledger.csv's `n_h5_device`. It can differ from `n_h5_store`, the
    local count, when a recording finished on the device but was not
    transferred. Only `folder_utc` and `n_h5_on_device` are read. Raises
    `ValueError` on another header, an empty cell or a repeated folder."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or tuple(reader.fieldnames) != _DEVICE_CONSOLE_LISTING_COLUMNS:
            raise ValueError(
                f"{path}: header {reader.fieldnames!r} does not match the "
                f"expected device console listing {_DEVICE_CONSOLE_LISTING_COLUMNS!r}."
            )
        n_h5_device_by_folder: dict[str, int] = {}
        for raw in reader:
            folder_utc_no_offset = (raw.get("folder_utc") or "").strip()
            n_h5_raw = (raw.get("n_h5_on_device") or "").strip()
            if not folder_utc_no_offset or not n_h5_raw:
                raise ValueError(f"{path}: row with missing folder_utc/n_h5_on_device: {raw!r}.")
            # The console's folder names lack the "+00-00" UTC offset of the
            # recording folders.
            folder_utc = f"{folder_utc_no_offset}+00-00"
            if folder_utc in n_h5_device_by_folder:
                raise ValueError(f"{path}: duplicate folder_utc {folder_utc!r}.")
            n_h5_device_by_folder[folder_utc] = int(n_h5_raw)
    return n_h5_device_by_folder


def _assert_console_listing_covers_registry(
    n_h5_device_by_folder: dict[str, int], registry_rows: Sequence["RegistryRow"]
) -> None:
    """Stop unless the console's file counts cover the registry folders
    outside the analysis set and no other, so that no ledger row lacks its
    `n_h5_device`."""
    expected = {r.folder_utc for r in registry_rows if r.level != "analysis"}
    listed = set(n_h5_device_by_folder)
    if listed != expected:
        raise ValueError(
            "device_console_listing.csv does not list exactly the registry "
            f"folders outside the analysis set: missing {sorted(expected - listed)}, "
            f"unexpected {sorted(listed - expected)}."
        )


def _read_config_json_timeout_s(folder: Path) -> float | None:
    """`timeout_s` from the folder's `config.json`, for a launch outside the
    analysis set with no `.h5` file (an unreadable `.h5` file stops
    `_build_attempt_ledger` instead). Returns `None` if the file is absent
    and raises if it is malformed."""
    config_path = folder / "config.json"
    if not config_path.exists():
        return None
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return float(data["timeout_s"])


def _group_paths_by_folder(paths: Sequence[Path]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for path in paths:
        grouped.setdefault(_folder_utc_from_path(path), []).append(path)
    return grouped


def _in_campaign(folder_utc: str, campaign_dates_utc: Sequence[str]) -> bool:
    """True if the folder's UTC calendar day lies within the campaign
    (design.yaml `corpus.campaign_dates_utc`, both ends inclusive)."""
    first_day, last_day = (str(d) for d in campaign_dates_utc)
    return first_day <= folder_utc[:10] <= last_day


def _split_paths_by_campaign(
    paths: Sequence[Path], *, corpus_spec: dict
) -> tuple[list[Path], list[str]]:
    """Apply design.yaml `corpus.out_of_campaign_folders`: return the
    recordings whose folder lies within the campaign and the sorted folders
    left out, for the caller to report. Raises `ValueError` on a rule other
    than `exclude_and_report`."""
    rule = corpus_spec["out_of_campaign_folders"]
    if rule != "exclude_and_report":
        raise ValueError(f"design.yaml corpus.out_of_campaign_folders: unknown rule {rule!r}.")
    campaign_dates_utc = corpus_spec["campaign_dates_utc"]
    kept = [p for p in paths if _in_campaign(_folder_utc_from_path(p), campaign_dates_utc)]
    excluded = sorted({_folder_utc_from_path(p) for p in paths} - {_folder_utc_from_path(p) for p in kept})
    return kept, excluded


def _assert_registry_within_campaign(rows: Sequence["RegistryRow"], *, corpus_spec: dict) -> None:
    """Every registry row must lie within the campaign: the registry
    covers the campaign only (design.yaml `corpus.campaign_dates_utc`)."""
    outside = [r.folder_utc for r in rows if not _in_campaign(r.folder_utc, corpus_spec["campaign_dates_utc"])]
    if outside:
        raise ValueError(
            f"{len(outside)} registry row(s) fall outside the campaign "
            f"{corpus_spec['campaign_dates_utc']} (design.yaml corpus.campaign_dates_utc): {outside}."
        )


def _hash_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file, read in chunks so that a recording of
    several GB is not held in memory at once."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_analysis_code_hash(*, script_paths: Sequence[Path]) -> tuple[str, str]:
    """`analysis_code_hash` and its source, `"content_sha256"`: the sha256 of
    the bytes of `script_paths` sorted by name, with line endings normalised
    to LF. Not a git commit, which cannot be recomputed outside a checkout,
    so every stage's guard would reject the released output. The commit is
    recorded apart, as information (`_current_git_commit`).
    """
    digest = hashlib.sha256()
    for path in sorted(script_paths):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    return digest.hexdigest(), "content_sha256"


def _current_git_commit(*, repo_root: Path) -> str | None:
    """HEAD commit for the `git_commit` column, as information: it is not part
    of `analysis_code_hash`, so its absence blocks nothing. `None` outside a
    git checkout, without git or when the lookup fails. A working tree with
    changes still gives HEAD.
    """
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return rev.stdout.strip() or None
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None


def _installed_cl_sdk_version() -> str:
    """Installed `cl-sdk` version, for the `cl_sdk_version` manifest column,
    read through `importlib.metadata` since `cl` is imported only in
    `read_recording`. Raises `RuntimeError` if it is missing, before `main()`
    reads any `.h5` file.
    """
    import importlib.metadata

    try:
        return importlib.metadata.version("cl-sdk")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "s01_extract: cl-sdk package version not found via "
            "importlib.metadata.version('cl-sdk'). cl-sdk must be installed "
            "(see README.md, it is obtained separately from Cortical Labs) "
            "so that its version is written to manifest.parquet."
        ) from exc


def _load_h5_root(paths_local_yaml: Path = _DEFAULT_PATHS_LOCAL_YAML) -> Path:
    """The .h5 recordings root of this machine, read from `paths.local.yaml`
    (not published; see `paths.local.yaml.example`). Raises if the file is
    missing or malformed.
    """
    if not paths_local_yaml.exists():
        raise FileNotFoundError(
            f"{paths_local_yaml} not found. Copy paths.local.yaml.example to "
            "paths.local.yaml and set h5_root to this machine's "
            ".h5 recordings directory."
        )
    config = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8")) or {}
    try:
        return Path(config["h5_root"])
    except (KeyError, TypeError) as exc:
        raise KeyError(f"{paths_local_yaml}: missing or malformed 'h5_root' key.") from exc


# The config-identity assert compares attrs["application"], as normalised
# JSON, across the analysis files, without the per-file fields
# (session_index, physical_execution_id, retry_of) and without the electrode
# map (`up_electrodes`, `down_electrodes`, `sensory_electrodes`,
# `config["assay_options"]`, `config["name"]`). The electrode map is set by
# the assay session (design.yaml `corpus.assay_session`), so it is compared on
# the other files only (`_extract_electrode_map_for_identity`).
#
# `config["timeout_s"]`, the run-time limit, is also left out: it can change
# between sessions. `build_manifest` checks that the three files of a session
# agree on it, and the attempt ledger reports it for every launch.
_CONFIG_IDENTITY_EXCLUDED_APPLICATION_KEYS = {
    "session_index",
    "physical_execution_id",
    "retry_of",
    "up_electrodes",
    "down_electrodes",
    "sensory_electrodes",
}

# The matching keys of attrs["application"]["config"]: `assay_options` and
# `name` belong to the electrode map, `timeout_s` is checked per session.
_CONFIG_IDENTITY_EXCLUDED_CONFIG_KEYS = {"assay_options", "name", "timeout_s"}


def _extract_config_for_identity(attrs: dict) -> dict:
    application = attrs.get("application")
    if not isinstance(application, dict):
        raise RuntimeError(f"attrs['application'] is not a dict: {application!r}.")
    result = {
        key: value
        for key, value in application.items()
        if key not in _CONFIG_IDENTITY_EXCLUDED_APPLICATION_KEYS
    }
    config = result.get("config")
    if isinstance(config, dict):
        result["config"] = {
            key: value
            for key, value in config.items()
            if key not in _CONFIG_IDENTITY_EXCLUDED_CONFIG_KEYS
        }
    return result


def _extract_electrode_map_for_identity(attrs: dict) -> dict:
    """The electrode map: the motor-decoding and feedback electrodes set by
    the assay session (design.yaml `corpus.assay_session`), asserted
    identical in the files of the other sessions.
    Not the measuring, reference and ground partition, which comes from
    design.yaml."""
    application = attrs.get("application")
    if not isinstance(application, dict):
        raise RuntimeError(f"attrs['application'] is not a dict: {application!r}.")
    config = application.get("config")
    if not isinstance(config, dict):
        raise RuntimeError(f"attrs['application']['config'] is not a dict: {config!r}.")
    return {
        "up_electrodes": application.get("up_electrodes"),
        "down_electrodes": application.get("down_electrodes"),
        "sensory_electrodes": application.get("sensory_electrodes"),
        "assay_options": config.get("assay_options"),
        "name": config.get("name"),
    }


def _extract_campaign_constants_for_identity(attrs: dict) -> dict:
    """`paddle_height_px` and its increments, `environment_size_px` and the
    `motor_decoding` block of one file, written to session_meta.json rather
    than as ticks.parquet columns. They are part of the configuration, so the
    config-identity assert of `build_manifest` covers them. The height
    increments are 0 in the campaign configuration, and
    `s07_paddle_diagnostics._assert_single_paddle_height` checks on the ticks
    that the height does not change.
    """
    try:
        config = attrs["application"]["config"]
        paddle = config["paddle"]
        motor_decoding = config["motor_decoding"]
        environment_size_px = config["environment_size_px"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            "attrs['application']['config']['paddle'/'motor_decoding'/"
            "'environment_size_px'] is missing."
        ) from exc
    return {
        "paddle_height_px": paddle["init_paddle_height_px"],
        "paddle_height_increment_px": paddle["height_increment_px"],
        "paddle_height_decrement_px": paddle["height_decrement_px"],
        "environment_size_px": environment_size_px,
        "motor_decoding": {
            "motor_regions_min_diff": motor_decoding["motor_regions_min_diff"],
            "is_burst_based": motor_decoding["is_burst_based"],
            "average_window_s": motor_decoding["average_window_s"],
            "react_window_s": motor_decoding["react_window_s"],
            "use_consensus_scaling": motor_decoding["use_consensus_scaling"],
        },
    }


def _json_normalize(obj: Any) -> str:
    """Canonical JSON string, so that configurations compare byte for byte."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _assert_all_identical(values: Sequence[Any], *, label: str) -> Any:
    """Raise `ValueError` unless every element of `values` is identical, and
    return the common value. Exact match only: no majority, no average."""
    if not values:
        raise ValueError(f"{label}: no values to compare.")
    first = values[0]
    mismatches = [i for i, v in enumerate(values) if v != first]
    if mismatches:
        raise ValueError(
            f"{label}: not identical across {len(values)} file(s) - first "
            f"mismatch at index {mismatches[0]}."
        )
    return first


def _parse_utc_datetime(value: Any) -> datetime:
    """Parse a `created_utc`-style root attribute into an aware `datetime`: a
    Unix timestamp in seconds gives UTC, and an ISO-8601 string keeps its own
    offset ('Z' is read as +00:00), without conversion to UTC.
    `_local_date` converts with `astimezone`, so the offset does not
    change the date. Anything else, or a string without an offset, raises
    `ValueError`.
    """
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            raise ValueError(f"{value!r} has no timezone offset; cannot treat as UTC.")
        return dt
    raise ValueError(f"Cannot parse {value!r} as a UTC timestamp.")


def _local_date(utc_value: Any, *, local_timezone: str) -> date:
    """Calendar date of a `created_utc`-style attribute in the laboratory's
    time zone (design.yaml `cohort.local_timezone`), the date used for `div`
    and `days_since_medium_change`."""
    dt = _parse_utc_datetime(utc_value)
    return dt.astimezone(ZoneInfo(local_timezone)).date()


def _coerce_date(value: date | str) -> date:
    """Accept an ISO date string or a `date`. PyYAML reads a bare
    `YYYY-MM-DD` in design.yaml as a `datetime.date`, while the unit tests
    pass plain strings; both name the same day."""
    return value if isinstance(value, date) else date.fromisoformat(value)


def _compute_div(session_date: date, *, div_anchor: dict) -> int:
    """`div`, days in vitro: the DIV of design.yaml `cohort.div_anchor` plus
    the days from its date to `session_date`, the local calendar date of the
    recording (`_local_date`).
    """
    anchor_date = _coerce_date(div_anchor["date"])
    return int(div_anchor["div"]) + (session_date - anchor_date).days


def _parse_medium_change_rule(rule: str) -> date:
    """Start date of the weekly series of design.yaml
    `cohort.medium_change_rule`, a rule of the form
    `"weekly_wednesday_from_YYYY-MM-DD"`. Raises `ValueError` on another form
    or a start that is not a Wednesday."""
    match = re.fullmatch(r"weekly_wednesday_from_(\d{4}-\d{2}-\d{2})", rule)
    if not match:
        raise ValueError(
            f"cohort.medium_change_rule = {rule!r} does not match the "
            "expected 'weekly_wednesday_from_YYYY-MM-DD' shape."
        )
    start = date.fromisoformat(match.group(1))
    if start.weekday() != 2:  # Monday=0 ... Wednesday=2
        raise ValueError(f"{start} (parsed from {rule!r}) is not a Wednesday.")
    return start


def _last_scheduled_wednesday(reference_date: date, *, series_start: date) -> date | None:
    """Last Wednesday of the weekly series on or before `reference_date`, or
    `None` if `reference_date` precedes the series."""
    if reference_date < series_start:
        return None
    weeks = (reference_date - series_start).days // 7
    return series_start + timedelta(days=7 * weeks)


def _compute_days_since_medium_change(
    session_date: date,
    *,
    medium_change_rule: str,
    medium_change_confirmed: Sequence[str],
) -> dict:
    """`days_since_medium_change`: days since the last Wednesday of the
    weekly series (design.yaml `cohort.medium_change_rule`) on or before
    `session_date`, with its provenance: `documented` when that Wednesday is
    in `medium_change_confirmed`, `scheduled` otherwise. The confirmed
    dates do not move the Wednesday. Raises `ValueError` when `session_date`
    precedes the series.
    """
    series_start = _parse_medium_change_rule(medium_change_rule)
    scheduled = _last_scheduled_wednesday(session_date, series_start=series_start)
    if scheduled is None:
        raise ValueError(
            f"{session_date} is before the medium-change series start "
            f"({series_start}, from cohort.medium_change_rule) - no "
            "scheduled medium change exists yet."
        )

    documented_dates = {_coerce_date(d) for d in medium_change_confirmed}
    provenance = "documented" if scheduled in documented_dates else "scheduled"

    return {
        "days_since_medium_change": (session_date - scheduled).days,
        "provenance": provenance,
    }


def _assert_ground_reference_silent(
    raw: RawEventTable,
    *,
    ground_channels: Sequence[int],
    reference_channels: Sequence[int],
) -> dict:
    """Check that the ground and reference electrodes carry no event in the
    `spikes` table of one file. A wrong `reference_channels` or
    `ground_channels` list in design.yaml shows up here as events on an
    electrode that should be silent, and raises `AssertionError`.

    The SDK's `_valid_common_layout` check needs the raw `samples`, which the
    pipeline does not read, so it is replaced by two parts: this one, run on
    every file, and `samples` non-zero on at most 10% of the frames of a
    ground electrode, run once outside the pipeline (CODEBOOK.md,
    session_meta.json).
    """
    silent_channels = set(ground_channels) | set(reference_channels)
    offending = sorted({int(ch) for ch in raw.channel if int(ch) in silent_channels})
    if offending:
        raise AssertionError(
            f"Ground/reference channel(s) {offending} carry events in the "
            "spikes table, where they must be silent. The "
            "reference_channels/ground_channels lists in design.yaml are "
            "wrong for this file."
        )
    return {"ground_reference_zero_events_checked": True}


def _filter_measuring_events(
    raw: RawEventTable,
    *,
    timestamps: TimestampBase,
    measuring_channels: Sequence[int],
) -> list[tuple[float, int]]:
    """The events of `measuring_channels` (resolved by
    `introspection_asserts`), with timestamps in float64 seconds on the
    `spikes` table's own base: the rows of events.parquet.
    """
    measuring = set(measuring_channels)
    return [
        (timestamps.to_seconds(int(ts), table="spikes"), int(ch))
        for ts, ch in zip(raw.timestamp, raw.channel)
        if int(ch) in measuring
    ]


def _stim_event_timestamps(raw: RawEventTable, *, timestamps: TimestampBase) -> list[float]:
    """The sorted unique timestamps of a raw `stims` table, in seconds: a
    command that stimulates several channels is one stimulus, so the channel
    is dropped. Timestamps use the `stims` table's own base."""
    return sorted({timestamps.to_seconds(int(ts), table="stims") for ts in raw.timestamp})


def _session_meta_entry(
    attrs: dict,
    *,
    introspection: dict,
    ground_reference_silence: dict,
    timestamps: TimestampBase,
    campaign_constants: dict,
) -> dict:
    """One file's `session_meta.json` entry (contents in CODEBOOK.md).
    `declared_rel_flag`, the file's own relative-timestamp flag, is kept as
    provenance only (see `TableTimestampBase`). Raises `KeyError` if the file
    has no such flag.
    """
    try:
        declared_rel_flag = attrs["file_format"]["stim_and_spike_timestamps_relative_to_start"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            "attrs['file_format']['stim_and_spike_timestamps_relative_to_start'] "
            "is missing."
        ) from exc
    return {
        "attrs": attrs,
        "introspection_asserts": introspection,
        "ground_reference_silence": ground_reference_silence,
        "declared_rel_flag": declared_rel_flag,
        # paddle_height_px, environment_size_px and motor_decoding, asserted
        # identical across the analysis files in build_manifest.
        "campaign_constants": campaign_constants,
        "timestamp_reconciliation": {
            "spikes": {"classification": timestamps.spikes.classification, "offset": timestamps.spikes.offset},
            "stims": {"classification": timestamps.stims.classification, "offset": timestamps.stims.offset},
            "gamestate_index": {
                "classification": timestamps.gamestate_index.classification,
                "offset": timestamps.gamestate_index.offset,
            },
            "motor_regions": {
                "classification": timestamps.motor_regions.classification,
                "offset": timestamps.motor_regions.offset,
            },
        },
        "sampling_frequency": attrs["sampling_frequency"],
    }


def _build_gamestate_ticks(
    ticks_raw: Sequence[tuple[int, dict]],
    *,
    timestamps: TimestampBase,
    ball_y_key: str,
    paddle_y_raw_key: str,
    paddle_height_key: str,
    expected_hit_pos_key: str,
    paddle_y_vel_key: str,
) -> list[GamestateTick]:
    """Turn the raw `(timestamp, decoded_tick_dict)` pairs into
    `GamestateTick`s, with the gamestate index's own timestamp base and the
    keys resolved by `introspection_asserts`. The raw y-position is the lower
    edge of the paddle, so `paddle_centre_y = paddle_y_raw + height_px / 2`.
    """
    result = []
    for raw_timestamp, tick in ticks_raw:
        paddle_y_raw = tick["paddle_state"][paddle_y_raw_key]
        result.append(
            GamestateTick(
                timestamp_s=timestamps.to_seconds(raw_timestamp, table="gamestate_index"),
                game_state=tick["game_state"],
                ball_y=tick["ball_state"][ball_y_key],
                paddle_y_raw=paddle_y_raw,
                paddle_centre_y=paddle_y_raw + tick["paddle_state"][paddle_height_key] / 2.0,
                paddle_y_vel_px_per_frame=tick["paddle_state"][paddle_y_vel_key],
                expected_hit_pos_y_px=tick["ball_state"][expected_hit_pos_key],
            )
        )
    return result


_MOTOR_ELECS_STATE_FIELDS = ("value", "gain", "recovery", "paddle_tracking", "paddle_gain")


def _validate_motor_regions_entry_shape(entry: dict) -> None:
    """Check that a decoded `motor_regions` entry has the expected shape
    before `_build_motor_regions_ticks` reads it. Raises `RuntimeError` on a
    missing key, a wrong type or an empty array."""
    try:
        for region_key in ("down_region_spikes", "up_region_spikes"):
            region = entry[region_key]
            for sub_key in ("sums", "means"):
                if len(region[sub_key]) == 0:
                    raise RuntimeError(f"{region_key}.{sub_key} is empty")
        paddle_action = entry["paddle_action"]
        for side_key in ("down_elecs_state", "up_elecs_state"):
            state = paddle_action[side_key]
            for field in _MOTOR_ELECS_STATE_FIELDS:
                _ = state[field]
        _ = paddle_action["max_gain"]
        _ = paddle_action["min_gain"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            "motor_regions entry does not match the expected shape "
            "{down_region_spikes: {sums, means}, up_region_spikes: {sums, "
            "means}, paddle_action: {down_elecs_state, up_elecs_state, "
            f"max_gain, min_gain}}}}. Observed entry: {entry!r}. Resolve it "
            "against the recording; the shape is never guessed."
        ) from exc


def _build_motor_regions_ticks(
    motor_regions_raw: Sequence[tuple[int, dict]], *, timestamps: TimestampBase
) -> list[MotorRegionsTick]:
    """Turn the raw `motor_regions` `(timestamp, decoded_dict)` pairs into
    `MotorRegionsTick`s, with the motor_regions index's own timestamp base.
    """
    result = []
    for raw_timestamp, entry in motor_regions_raw:
        _validate_motor_regions_entry_shape(entry)
        down_spikes = entry["down_region_spikes"]
        up_spikes = entry["up_region_spikes"]
        paddle_action = entry["paddle_action"]
        down_state = paddle_action["down_elecs_state"]
        up_state = paddle_action["up_elecs_state"]
        result.append(
            MotorRegionsTick(
                timestamp_s=timestamps.to_seconds(raw_timestamp, table="motor_regions"),
                down_region_spikes_sums=[float(v) for v in down_spikes["sums"]],
                down_region_spikes_means=[float(v) for v in down_spikes["means"]],
                up_region_spikes_sums=[float(v) for v in up_spikes["sums"]],
                up_region_spikes_means=[float(v) for v in up_spikes["means"]],
                paddle_action_down_value=float(down_state["value"]),
                paddle_action_down_gain=float(down_state["gain"]),
                paddle_action_down_recovery=float(down_state["recovery"]),
                paddle_action_down_paddle_tracking=float(down_state["paddle_tracking"]),
                paddle_action_down_paddle_gain=float(down_state["paddle_gain"]),
                paddle_action_up_value=float(up_state["value"]),
                paddle_action_up_gain=float(up_state["gain"]),
                paddle_action_up_recovery=float(up_state["recovery"]),
                paddle_action_up_paddle_tracking=float(up_state["paddle_tracking"]),
                paddle_action_up_paddle_gain=float(up_state["paddle_gain"]),
                paddle_action_max_gain=float(paddle_action["max_gain"]),
                paddle_action_min_gain=float(paddle_action["min_gain"]),
            )
        )
    return result


def _check_termination_coherence(ticks: Sequence[GamestateTick], events: Sequence[GameEvent]) -> dict:
    """Whether a phase ends coherently: its last game event is a MISS and its
    last tick is in POST_GAME. The phase duration is not checked. It only
    reports: the caller decides, and `_process_one_file` requires a coherent
    end of every analysis file. Raises `ValueError` on zero ticks.
    """
    if not ticks:
        raise ValueError("Cannot assert termination coherence on zero ticks.")
    final_game_state = ticks[-1].game_state
    final_event_kind = events[-1].kind if events else None
    return {
        "final_game_state": final_game_state,
        "final_event_kind": final_event_kind,
        "coherent": final_event_kind == "MISS" and final_game_state == "POST_GAME",
    }


def _extract_max_game_time_and_timeout_s(attrs: dict) -> tuple[float, float]:
    """`max_game_time_s` and `timeout_s` from the file's own
    `application["config"]`, not from design.yaml (note (b) above
    `build_manifest`). Raises `KeyError` if either is missing.
    """
    try:
        config = attrs["application"]["config"]
        max_game_time_s = config["max_game_time_s"]
        timeout_s = config["timeout_s"]
    except (KeyError, TypeError) as exc:
        raise KeyError(
            "attrs['application']['config']['max_game_time_s']/['timeout_s'] "
            "is missing; every recording of the campaign has both, and they "
            "are read from the file, never assumed."
        ) from exc
    return float(max_game_time_s), float(timeout_s)


def _extract_detector_version(attrs: dict) -> str:
    """`detector_version`: the file's root attribute `git_tag` (for example
    `beta-v0.30-4`), required by `build_manifest` to be the same in all
    analysis files. Raises `KeyError` if it is missing.
    """
    try:
        git_tag = attrs["git_tag"]
    except KeyError as exc:
        raise KeyError(
            "attrs['git_tag'] is missing: detector_version is git_tag, read "
            "from the root attributes of each file, never assumed."
        ) from exc
    return str(git_tag)


@dataclass(frozen=True)
class ManifestRow:
    """One row of `manifest.parquet` (columns in CODEBOOK.md). How a launch
    ended is recorded in `diagnostics/attempt_ledger.csv` (`termination_cause`).
    """

    folder_utc: str
    path: Path
    file_hash_sha256: str
    level: str
    measure_id: str | None
    phase: str
    phase_ordinal: int
    """The recording's `application["session_index"]`, named as in
    `PhaseTables.phase_ordinal`."""
    session_order: int
    """The chronological rank (0..N-1) of `folder_utc` among the analysis
    folders of the run, computed by `build_manifest` and by no other stage:
    the session axis of campaign order."""
    physical_execution_id: Any
    retry_of: Any
    execution_identity_provenance: str
    recording_duration_s: float
    phase_duration_s: float
    tail_s: float | None
    termination: dict
    div: int
    days_since_medium_change: int
    days_since_medium_change_provenance: str
    detector_version: str
    analysis_code_hash: str
    """Hash of the analysis code (not `detector_version`, which identifies
    the recorder)."""
    analysis_code_hash_source: str
    """`"content_sha256"`: the hash does not depend on git (see
    `_compute_analysis_code_hash`)."""
    git_commit: str | None
    """HEAD commit at run time, as information only; `None` outside a git
    checkout. Not part of `analysis_code_hash`."""
    config_sha256: str
    """sha256 of the bytes of design.yaml."""
    cl_sdk_version: str
    """Installed `cl-sdk` version, required and recorded for every run."""


def _process_one_file(
    path: Path,
    *,
    registry_row: RegistryRow,
    expected_channels: dict,
    div_anchor: dict,
    medium_change_rule: str,
    medium_change_confirmed: Sequence[str],
    local_timezone: str,
    require_coherent_termination: bool,
    session_order: int,
    analysis_code_hash: str,
    analysis_code_hash_source: str,
    git_commit: str | None,
    config_sha256: str,
    cl_sdk_version: str,
) -> tuple[ManifestRow, dict, dict, dict, PhaseTables, dict, dict]:
    """Read and process one `.h5` file. Returns its `ManifestRow`, its
    configuration, channel partition and electrode map, its `PhaseTables`,
    its session_meta.json entry and its campaign constants. The caller
    asserts the identity of the configuration and of the electrode map.
    `session_order`, the hashes and `git_commit` do not depend on the file
    and are computed once by the caller.
    """
    # Narrows the type only: build_manifest has already stopped on any folder
    # in `paths` whose level is blank (the `unresolved_folders` check).
    assert registry_row.level is not None
    level = registry_row.level

    spikes_raw, stims_raw, ticks_raw, attrs, motor_regions_raw = read_recording(path)

    timestamps = resolve_timestamps(
        attrs,
        spikes_timestamps=spikes_raw.timestamp,
        stims_timestamps=stims_raw.timestamp,
        gamestate_timestamps=[raw_timestamp for raw_timestamp, _ in ticks_raw],
        motor_regions_timestamps=[raw_timestamp for raw_timestamp, _ in motor_regions_raw],
    )
    phase = phase_identity(attrs)
    _assert_session_plan_coherent(
        attrs, session_index=attrs["application"]["session_index"], phase=phase
    )
    introspection = introspection_asserts(attrs, ticks_raw, expected_channels=expected_channels)

    ticks = _build_gamestate_ticks(
        ticks_raw,
        timestamps=timestamps,
        ball_y_key=introspection["ball_y_key"],
        paddle_y_raw_key=introspection["paddle_y_raw_key"],
        paddle_height_key=introspection["paddle_height_key"],
        expected_hit_pos_key=introspection["expected_hit_pos_key"],
        paddle_y_vel_key=introspection["paddle_y_vel_key"],
    )
    if not ticks:
        raise ValueError(f"{path}: zero gamestate ticks; cannot compute phase_duration_s.")
    events = extract_game_events(ticks)

    recording_duration_s = float(attrs["duration_seconds"])
    phase_duration_s = ticks[-1].timestamp_s - ticks[0].timestamp_s
    max_game_time_s, timeout_s = _extract_max_game_time_and_timeout_s(attrs)
    detector_version = _extract_detector_version(attrs)

    termination = _check_termination_coherence(ticks, events)
    if require_coherent_termination and not termination["coherent"]:
        raise ValueError(
            f"{path}: incoherent termination for an analysis file (the last "
            f"event must be a MISS and the last tick POST_GAME) - {termination!r}."
        )

    tail_s = phase_duration_s - max_game_time_s if phase_duration_s >= max_game_time_s else None
    if require_coherent_termination and tail_s is None:
        raise ValueError(
            f"{path}: phase_duration_s = {phase_duration_s!r} < "
            f"max_game_time_s = {max_game_time_s!r} for an analysis file "
            "(an analysis phase lasts at least max_game_time_s)."
        )

    # A consistency check on the registry's `attempt_outcome`, which
    # manifest.parquet does not store.
    if registry_row.attempt_outcome == "failed" and level != "not_analysed":
        raise ValueError(
            f"{path}: the registry marks {registry_row.folder_utc!r} attempt_outcome="
            f"'failed' but its level is {level!r}: 'failed' applies only to "
            "launches outside the analysis set. Correct the registry."
        )

    session_date = _local_date(attrs.get("created_utc"), local_timezone=local_timezone)
    div = _compute_div(session_date, div_anchor=div_anchor)
    medium_change = _compute_days_since_medium_change(
        session_date,
        medium_change_rule=medium_change_rule,
        medium_change_confirmed=medium_change_confirmed,
    )

    # Already validated by phase_identity; written as `phase_ordinal`.
    phase_ordinal = attrs["application"]["session_index"]

    execution_identity = introspection["execution_identity"]
    if execution_identity["provenance"] == "registry_required":
        # Not in the file's attributes, and the registry has no such column:
        # the folder name, shared by the three files of a launch, is the one
        # value that needs no guess. retry_of could come only from the
        # free-text note, which is not an input, so it stays None.
        physical_execution_id = registry_row.folder_utc
        retry_of = None
        execution_identity_provenance = "registry_folder_utc"
    else:
        physical_execution_id = execution_identity["physical_execution_id"]
        retry_of = execution_identity["retry_of"]
        execution_identity_provenance = execution_identity["provenance"]

    manifest_row = ManifestRow(
        folder_utc=registry_row.folder_utc,
        path=path,
        file_hash_sha256=_hash_file(path),
        level=level,
        measure_id=registry_row.measure_id,
        phase=phase,
        phase_ordinal=phase_ordinal,
        session_order=session_order,
        physical_execution_id=physical_execution_id,
        retry_of=retry_of,
        execution_identity_provenance=execution_identity_provenance,
        recording_duration_s=recording_duration_s,
        phase_duration_s=phase_duration_s,
        tail_s=tail_s,
        termination=termination,
        div=div,
        days_since_medium_change=medium_change["days_since_medium_change"],
        days_since_medium_change_provenance=medium_change["provenance"],
        detector_version=detector_version,
        analysis_code_hash=analysis_code_hash,
        analysis_code_hash_source=analysis_code_hash_source,
        git_commit=git_commit,
        config_sha256=config_sha256,
        cl_sdk_version=cl_sdk_version,
    )
    ground_reference_silence = _assert_ground_reference_silent(
        spikes_raw,
        ground_channels=introspection["channels"]["ground"],
        reference_channels=introspection["channels"]["reference"],
    )
    spike_events = _filter_measuring_events(
        spikes_raw, timestamps=timestamps, measuring_channels=introspection["channels"]["measuring"]
    )
    stims = _stim_event_timestamps(stims_raw, timestamps=timestamps)
    motor_regions_ticks = _build_motor_regions_ticks(motor_regions_raw, timestamps=timestamps)
    phase_tables = PhaseTables(
        folder_utc=registry_row.folder_utc,
        measure_id=registry_row.measure_id,
        phase=phase,
        phase_ordinal=phase_ordinal,
        physical_execution_id=physical_execution_id,
        events=spike_events,
        stims=stims,
        ticks=ticks,
        game_events=events,
        motor_regions=motor_regions_ticks,
    )
    campaign_constants = _extract_campaign_constants_for_identity(attrs)
    session_meta_entry = _session_meta_entry(
        attrs,
        introspection=introspection,
        ground_reference_silence=ground_reference_silence,
        timestamps=timestamps,
        campaign_constants=campaign_constants,
    )

    return (
        manifest_row,
        _extract_config_for_identity(attrs),
        introspection["channels"],
        _extract_electrode_map_for_identity(attrs),
        phase_tables,
        session_meta_entry,
        campaign_constants,
    )


@dataclass(frozen=True)
class AttemptLedgerRow:
    """One row of `diagnostics/attempt_ledger.csv`, one per registry folder
    (columns in CODEBOOK.md). How each launch ended comes from the device run
    history and the local `.h5` files, not from the registry's
    `attempt_outcome`."""

    folder_utc: str
    launch_utc: str
    session_day_utc: str
    measure_id: str | None
    level: str
    protocol_launch: bool
    console_status: str | None
    console_duration_s: float | None
    timeout_s: float | str
    """A float from the `.h5` attributes or a `config.json`, or the string
    `"not_in_store"` when neither exists."""
    n_h5_store: int
    n_h5_device: int | None
    """The `.h5` count of the device console (`_read_n_h5_device`),
    empty for the analysis sessions, which the console table does not list."""
    phase_duration_s_G1: float | None
    phase_duration_s_Rest: float | None
    phase_duration_s_G2: float | None
    tail_s_G1: float | None
    tail_s_Rest: float | None
    tail_s_G2: float | None
    killed_phase: int | None
    """The `session_index` of G2, the phase in progress when the run-time
    limit stopped the launch, and `None` for every other
    `termination_cause`."""
    session_day_outcome: str
    """`"completed"` | `"not_completed"`: an attribute of the session-day,
    repeated on every launch of that day."""
    termination_cause: str
    termination_cause_source: str
    relaunch_of: str | None
    note: str | None


_INCOMPLETE_TERMINATION_CAUSES = frozenset({
    "run_time_limit_G2_windows_complete",
    "run_time_limit_G2_incomplete",
    "recording_error_end_G1",
})
"""The `termination_cause` values of a launch that did not complete. The next
launch of the same UTC day, if it is a protocol launch, is its relaunch, and
the session-day groups and their `session_day_outcome` follow from that
(`_build_attempt_ledger`)."""


def _folder_termination_cause(
    *,
    folder_utc: str,
    is_analysed: bool,
    device_row: DeviceRunHistoryRow | None,
    n_h5_store: int,
    phase_payloads: dict[str, dict],
    analysis_window_s: float,
    protocol_config_marker: str,
) -> str:
    """`termination_cause` of one launch, from the run history and the
    recordings, not from its date. The rules are tried in order. The
    other-configuration rule comes before the not-in-store rule because a
    launch of another configuration can be `Completed` on the device with no
    local `.h5` file, and only its `config` text tells it apart: a launch of
    the campaign's configuration contains `protocol_config_marker`
    (design.yaml `corpus.protocol_config_marker`). Raises `ValueError` when
    the evidence is missing or no rule applies.
    """
    if is_analysed:
        return "completed_analysed"
    if device_row is None:
        raise ValueError(
            f"{folder_utc}: no matching Pong row in device_run_history.csv "
            "and not one of the analysis folders, so there is no evidence to "
            "classify the launch."
        )
    if device_row.status == "Timed out":
        if "G2" not in phase_payloads:
            raise ValueError(
                f"{folder_utc}: console_status='Timed out' but no readable "
                "G2 phase file - cannot determine window completeness."
            )
        g2_ticks = phase_payloads["G2"]["ticks"]
        g2_duration_s = g2_ticks[-1].timestamp_s - g2_ticks[0].timestamp_s
        return (
            "run_time_limit_G2_windows_complete" if g2_duration_s >= analysis_window_s
            else "run_time_limit_G2_incomplete"
        )
    if device_row.status == "Failed":
        return "recording_error_end_G1"
    if protocol_config_marker not in device_row.config:
        return "other_configuration_test"
    if device_row.status == "Completed" and n_h5_store < 3:
        return "completed_recordings_not_in_store"
    raise ValueError(
        f"{folder_utc}: console_status={device_row.status!r}, "
        f"config={device_row.config!r}, n_h5_store={n_h5_store} matches "
        "no termination_cause rule; a new case needs a new rule."
    )


def _build_attempt_ledger(
    corpus_rows: Sequence[ManifestRow],
    registry_rows: Sequence[RegistryRow],
    device_run_history_rows: Sequence[DeviceRunHistoryRow],
    *,
    h5_root: Path,
    expected_channels: dict,
    analysis_window_s: float,
    timeout_s_by_measure_id: dict[str, float],
    n_h5_device_by_folder: dict[str, int],
    protocol_config_marker: str,
    device_records_read_utc: str,
) -> list[AttemptLedgerRow]:
    """The rows of `diagnostics/attempt_ledger.csv`, one per registry folder,
    classified from the device run history and the local `.h5` files.
    `timeout_s_by_measure_id` holds the `timeout_s` of each analysis session
    as `build_manifest` checked it, so that no `.h5` file is read twice.
    `device_records_read_utc` is the day the device records were read
    (design.yaml `corpus.device_records_read_utc`), named in
    `termination_cause_source`. Raises `ValueError` on a launch it cannot read
    or classify.
    """
    # The analysis folders reuse the manifest rows already built, so no
    # multi-GB file is read twice. `analysis_folders` is limited to
    # `corpus_rows`, so a partial `paths` (as in the unit tests) gives a
    # partial but consistent ledger. The other folders come from the registry
    # and `h5_root`, whatever `paths` contains.
    analysed_phase_by_folder: dict[str, dict[str, ManifestRow]] = {}
    for r in corpus_rows:
        analysed_phase_by_folder.setdefault(r.folder_utc, {})[r.phase] = r
    analysis_folders = set(analysed_phase_by_folder)

    in_scope = sorted(
        (
            row for row in registry_rows
            if row.level != "analysis" or row.folder_utc in analysis_folders
        ),
        key=lambda r: r.folder_utc,
    )

    device_by_minute: dict[str, DeviceRunHistoryRow] = {}
    for d in device_run_history_rows:
        if d.app != "Pong":
            continue
        if d.start_utc in device_by_minute:
            raise ValueError(f"device_run_history.csv: duplicate Pong start_utc {d.start_utc!r}.")
        device_by_minute[d.start_utc] = d
    # The first UTC day of the run history: a launch before it has no
    # console evidence (termination_cause_source).
    console_start_utc = min((d.start_utc[:10] for d in device_run_history_rows), default=None)

    # Pass 1: per-folder evidence and termination_cause.
    intermediate: dict[str, dict[str, Any]] = {}
    for row in in_scope:
        folder_utc = row.folder_utc
        folder_path = h5_root / folder_utc
        h5_paths = sorted(folder_path.glob("*.h5"))
        n_h5_store = len(h5_paths)
        is_analysed = folder_utc in analysis_folders
        device_row = device_by_minute.get(_folder_utc_minute_key(folder_utc))
        if device_row is not None and device_row.start_utc[:10] != folder_utc[:10]:
            raise ValueError(
                f"{folder_utc}: matched device history row "
                f"{device_row.start_utc!r} has a different UTC calendar date."
            )

        # The phases of a launch outside the analysis set are read once
        # here, to find completeness, durations and timeout_s.
        phase_payloads: dict[str, dict] = {}
        if not is_analysed:
            payloads = []
            for path in h5_paths:
                readable_status, read_error, payload = _read_one_time_limited_phase(
                    path, expected_channels=expected_channels
                )
                if readable_status != "readable":
                    raise ValueError(
                        f"{folder_utc}: {path.name} is {readable_status} "
                        f"({read_error}); the launch cannot be classified "
                        "without reading it."
                    )
                payloads.append(payload)
            phase_payloads = _payloads_by_phase(folder_utc, payloads)

        termination_cause = _folder_termination_cause(
            folder_utc=folder_utc, is_analysed=is_analysed, device_row=device_row,
            n_h5_store=n_h5_store, phase_payloads=phase_payloads,
            analysis_window_s=analysis_window_s, protocol_config_marker=protocol_config_marker,
        )

        phase_duration: dict[str, float | None] = {"G1": None, "REST": None, "G2": None}
        tail: dict[str, float | None] = {"G1": None, "REST": None, "G2": None}
        if is_analysed:
            for phase, mrow in analysed_phase_by_folder[folder_utc].items():
                phase_duration[phase] = mrow.phase_duration_s
                tail[phase] = mrow.tail_s
        else:
            for phase, payload in phase_payloads.items():
                ticks = payload["ticks"]
                duration_s = ticks[-1].timestamp_s - ticks[0].timestamp_s
                phase_duration[phase] = duration_s
                tail[phase] = duration_s - analysis_window_s if duration_s >= analysis_window_s else None

        killed_phase = (
            phase_payloads["G2"]["session_index"] if termination_cause.startswith("run_time_limit_") else None
        )

        if is_analysed:
            timeout_s: float | str = timeout_s_by_measure_id[row.measure_id]
        elif phase_payloads:
            # From the G1 file, the first of the launch: a launch with
            # files but no G1 file stops here.
            timeout_s = phase_payloads["G1"]["timeout_s"]
        else:
            config_timeout_s = _read_config_json_timeout_s(folder_path)
            timeout_s = config_timeout_s if config_timeout_s is not None else "not_in_store"

        intermediate[folder_utc] = dict(
            row=row, n_h5_store=n_h5_store, device_row=device_row,
            termination_cause=termination_cause,
            phase_duration=phase_duration, tail=tail, killed_phase=killed_phase,
            timeout_s=timeout_s,
        )

    # Pass 2: relaunch_of and session-day groups. A protocol launch is a
    # relaunch of the previous launch of its UTC day when that launch did not
    # complete. Any other launch opens a session-day of its own.
    by_day: dict[str, list[str]] = {}
    for row in in_scope:
        by_day.setdefault(row.folder_utc[:10], []).append(row.folder_utc)

    groups: dict[str, list[str]] = {}
    relaunch_of_by_folder: dict[str, str | None] = {}
    for day_folders in by_day.values():
        previous_folder: str | None = None
        current_group_key: str | None = None
        for folder_utc in sorted(day_folders):
            protocol_launch = intermediate[folder_utc]["termination_cause"] != "other_configuration_test"
            previous_incomplete = (
                previous_folder is not None
                and intermediate[previous_folder]["termination_cause"] in _INCOMPLETE_TERMINATION_CAUSES
            )
            if protocol_launch and previous_incomplete:
                relaunch_of_by_folder[folder_utc] = previous_folder
                groups[current_group_key].append(folder_utc)
            else:
                relaunch_of_by_folder[folder_utc] = None
                current_group_key = folder_utc
                groups[current_group_key] = [folder_utc]
            previous_folder = folder_utc

    # Two session-days can share a UTC date: a launch after a completed one
    # opens its own session-day. The first launch of each such session-day
    # gets a note naming the others.
    note_by_folder: dict[str, str] = {}
    for day_folders in by_day.values():
        roots = [f for f in sorted(day_folders) if f in groups]
        if len(roots) > 1:
            for root in roots:
                others = ", ".join(f for f in roots if f != root)
                note_by_folder[root] = (
                    f"shares its UTC calendar date with {others} but is a distinct session, not a retry."
                )

    # Pass 3: session_day_outcome, which needs the cause of every member of
    # the group.
    session_day_outcome_by_folder: dict[str, str] = {}
    for members in groups.values():
        outcome = (
            "completed"
            if any(intermediate[m]["termination_cause"] == "completed_analysed" for m in members)
            else "not_completed"
        )
        for m in members:
            session_day_outcome_by_folder[m] = outcome

    # Pass 4: assemble the rows, in folder_utc order.
    ledger_rows: list[AttemptLedgerRow] = []
    for row in in_scope:
        folder_utc = row.folder_utc
        info = intermediate[folder_utc]
        device_row = info["device_row"]
        ledger_rows.append(
            AttemptLedgerRow(
                folder_utc=folder_utc,
                launch_utc=f"{folder_utc[:10]} {folder_utc[11:13]}:{folder_utc[14:16]}:{folder_utc[17:19]}",
                session_day_utc=folder_utc[:10],
                measure_id=row.measure_id,
                level=row.level,
                protocol_launch=info["termination_cause"] != "other_configuration_test",
                console_status=device_row.status if device_row else None,
                console_duration_s=(
                    _parse_console_duration_s(device_row.duration_raw) if device_row else None
                ),
                timeout_s=info["timeout_s"],
                n_h5_store=info["n_h5_store"],
                n_h5_device=n_h5_device_by_folder.get(folder_utc),
                phase_duration_s_G1=info["phase_duration"]["G1"],
                phase_duration_s_Rest=info["phase_duration"]["REST"],
                phase_duration_s_G2=info["phase_duration"]["G2"],
                tail_s_G1=info["tail"]["G1"], tail_s_Rest=info["tail"]["REST"], tail_s_G2=info["tail"]["G2"],
                killed_phase=info["killed_phase"],
                session_day_outcome=session_day_outcome_by_folder[folder_utc],
                termination_cause=info["termination_cause"],
                termination_cause_source=(
                    f"device application manager (run history, error log, file listing) read "
                    f"{device_records_read_utc}; recording attributes"
                    if device_row is not None
                    else f"recording attributes (predates device console history, which starts {console_start_utc})"
                    if console_start_utc is not None
                    else "recording attributes (no device console history)"
                ),
                relaunch_of=relaunch_of_by_folder[folder_utc],
                note=note_by_folder.get(folder_utc),
            )
        )

    return ledger_rows


def _build_registry_all(
    registry_rows: Sequence[RegistryRow],
    attempt_ledger: Sequence[AttemptLedgerRow],
) -> list[dict]:
    """The rows of `diagnostics/registry_all.csv`: every registry row, by
    folder, with the `termination_cause` of its attempt_ledger row."""
    cause_by_folder = {r.folder_utc: r.termination_cause for r in attempt_ledger}
    return [
        {
            "folder_utc": row.folder_utc,
            "measure_id": row.measure_id,
            "level": row.level,
            "attempt_outcome": row.attempt_outcome,
            "note": row.note,
            "termination_cause": cause_by_folder.get(row.folder_utc),
        }
        for row in sorted(registry_rows, key=lambda r: r.folder_utc)
    ]


def build_manifest(
    paths: Sequence[Path],
    registry: Path,
    *,
    expected_channels: dict,
    corpus_spec: dict,
    div_anchor: dict,
    medium_change_rule: str,
    medium_change_confirmed: Sequence[str],
    local_timezone: str,
    analysis_code_hash: str,
    analysis_code_hash_source: str,
    git_commit: str | None,
    config_sha256: str,
    cl_sdk_version: str,
    h5_root: Path,
    device_run_history_rows: Sequence[DeviceRunHistoryRow],
    analysis_window_s: float,
    n_h5_device_by_folder: dict[str, int],
    on_file_processed: Callable[[Path], None] | None = None,
) -> dict:
    """Build manifest.parquet, the per-phase tables and the campaign tables in
    memory, from the analysis folders of `paths` and the session registry.

    `expected_channels` and `corpus_spec` are the design.yaml blocks
    `neural.channels` and `corpus`, and `div_anchor`, `medium_change_rule`,
    `medium_change_confirmed` and `local_timezone` keys of its `cohort`
    block. The hashes,
    `git_commit` and `cl_sdk_version` are computed once by the caller and
    written on every row. `h5_root`, `device_run_history_rows`,
    `analysis_window_s` and `n_h5_device_by_folder` serve
    `_build_attempt_ledger`, which finds the files of the other launches
    under `h5_root`. `on_file_processed`, if given, is called after each
    `.h5` file, for progress only. `session_order` is the chronological rank
    (0..N-1) of each analysis folder of `paths`, computed here only.

    Raises `ValueError` if:
      - the registry is malformed, its counts disagree with design.yaml
        (`_validate_registry`) or it marks an analysis folder `failed`
      - a folder of `paths` is not in the registry or has a blank level
      - an analysis folder does not have 3 files with `session_index` 0, 1
        and 2
      - the configuration (without the electrode map and `timeout_s`)
        differs across the analysis files, the electrode map across the files
        of the sessions other than the assay (`corpus_spec["assay_session"]`)
        or `detector_version` across the analysis files
      - `timeout_s` differs across the three files of a session
      - an analysis file does not end with a MISS and POST_GAME, or is
        shorter than `max_game_time_s`
      - the number of analysis files differs from `corpus_spec["files"]`
      - `_build_attempt_ledger` cannot read or classify a launch
      - registry_all.csv or attempt_ledger.csv would have a number of rows
        other than design.yaml declares, or an analysed launch of the ledger
        is not backed by 3 manifest rows.

    A partial `paths`, as in the unit tests, gives a partial but consistent
    result. Returns a dict with the manifest rows (`corpus`), `phase_tables`,
    `session_meta`, `attempt_ledger`, `registry_all` and the values shared by
    the analysis files (`config`, `electrode_map`, `detector_version`,
    `campaign_constants`). Its `warnings` are the findings that do not stop
    the run.
    """
    registry_rows = _read_registry(registry)
    warnings = _validate_registry(registry_rows, corpus_spec=corpus_spec)
    rows_by_folder = {row.folder_utc: row for row in registry_rows}

    grouped_paths = _group_paths_by_folder(paths)

    missing_from_registry = sorted(folder for folder in grouped_paths if folder not in rows_by_folder)
    if missing_from_registry:
        raise ValueError(
            f"{len(missing_from_registry)} folder(s) in `paths` have no "
            f"entry in the session registry: {missing_from_registry}."
        )

    unresolved_folders = sorted(
        folder for folder in grouped_paths if rows_by_folder[folder].level is None
    )
    if unresolved_folders:
        raise ValueError(
            f"{len(unresolved_folders)} folder(s) in `paths` have a blank "
            f"level in the session registry: {unresolved_folders}. The note "
            "is not an input: set the level in the registry before "
            "build_manifest can register them."
        )

    # session_order: chronological rank of folder_utc (a UTC timestamp
    # string sorts chronologically) among the analysis folders in `paths`.
    # No other stage recomputes it.
    session_order_by_folder = {
        folder: order
        for order, folder in enumerate(
            sorted(folder for folder in grouped_paths if rows_by_folder[folder].level == "analysis")
        )
    }

    assay_session = corpus_spec["assay_session"]

    corpus_rows: list[ManifestRow] = []
    configs: list[str] = []
    electrode_maps_post_assay: list[str] = []
    timeout_s_values_by_measure_id: dict[str, list[Any]] = {}
    campaign_constants_list: list[str] = []
    phase_tables: list[PhaseTables] = []
    session_meta: dict[str, dict] = {}

    for folder in sorted(grouped_paths):
        row = rows_by_folder[folder]
        file_paths = sorted(grouped_paths[folder])

        # manifest.parquet holds the analysis phases only. The other launches
        # enter registry_all.csv and attempt_ledger.csv, built below from the
        # registry.
        if row.level != "analysis":
            continue

        if len(file_paths) != 3:
            raise ValueError(
                f"Analysis folder {folder!r} has {len(file_paths)} file(s), "
                "expected exactly 3 (G1, REST, G2)."
            )

        folder_phase_ordinals: list[int] = []
        for path in file_paths:
            (
                manifest_row, config, _channels, electrode_map, file_phase_tables,
                file_session_meta, campaign_constants,
            ) = _process_one_file(
                path,
                registry_row=row,
                expected_channels=expected_channels,
                div_anchor=div_anchor,
                medium_change_rule=medium_change_rule,
                medium_change_confirmed=medium_change_confirmed,
                local_timezone=local_timezone,
                require_coherent_termination=True,
                session_order=session_order_by_folder[folder],
                analysis_code_hash=analysis_code_hash,
                analysis_code_hash_source=analysis_code_hash_source,
                git_commit=git_commit,
                config_sha256=config_sha256,
                cl_sdk_version=cl_sdk_version,
            )
            folder_phase_ordinals.append(manifest_row.phase_ordinal)
            session_meta[str(path)] = file_session_meta
            if on_file_processed is not None:
                on_file_processed(path)

            corpus_rows.append(manifest_row)
            configs.append(_json_normalize(config))
            timeout_s_values_by_measure_id.setdefault(row.measure_id, []).append(
                file_session_meta["attrs"]["application"]["config"]["timeout_s"]
            )
            if row.measure_id != assay_session:
                electrode_maps_post_assay.append(_json_normalize(electrode_map))
            campaign_constants_list.append(_json_normalize(campaign_constants))
            phase_tables.append(file_phase_tables)

        if sorted(folder_phase_ordinals) != [0, 1, 2]:
            raise ValueError(
                f"Analysis folder {folder!r} has phase_ordinal values "
                f"{folder_phase_ordinals}, expected exactly {{0,1,2}} "
                "without duplicates."
            )

    if len(corpus_rows) != corpus_spec["files"]:
        raise ValueError(
            f"Built {len(corpus_rows)} analysis manifest row(s), expected "
            f"corpus_spec['files'] = {corpus_spec['files']} "
            "(design.yaml corpus.files)."
        )

    shared_config = json.loads(
        _assert_all_identical(configs, label=f"config identity ({len(configs)} analysis files)")
    )
    shared_map = json.loads(
        _assert_all_identical(
            electrode_maps_post_assay,
            label=f"electrode map identity ({len(electrode_maps_post_assay)} files after the assay)",
        )
    )
    shared_detector_version = _assert_all_identical(
        [r.detector_version for r in corpus_rows],
        label=f"detector_version identity ({len(corpus_rows)} analysis files)",
    )
    # campaign_constants is a function of `config`, whose identity across
    # the files `shared_config` already asserts, so a second assert on a
    # subset of the same fields could never fail first.
    shared_campaign_constants = json.loads(campaign_constants_list[0])

    # The timeout_s of each analysis session, the same in its three files,
    # reused by the ledger so that no `.h5` file is read twice.
    timeout_s_by_measure_id: dict[str, float] = {
        measure_id: float(
            _assert_all_identical(values, label=f"timeout_s identity (the files of {measure_id})")
        )
        for measure_id, values in timeout_s_values_by_measure_id.items()
    }

    attempt_ledger = _build_attempt_ledger(
        corpus_rows, registry_rows, device_run_history_rows,
        h5_root=h5_root, expected_channels=expected_channels,
        analysis_window_s=analysis_window_s, timeout_s_by_measure_id=timeout_s_by_measure_id,
        n_h5_device_by_folder=n_h5_device_by_folder,
        protocol_config_marker=corpus_spec["protocol_config_marker"],
        device_records_read_utc=str(corpus_spec["device_records_read_utc"]),
    )
    registry_all = _build_registry_all(registry_rows, attempt_ledger)

    # Row counts of the campaign tables: no row is lost and none is counted
    # twice.
    if len(registry_all) != corpus_spec["registry_rows"]:
        raise ValueError(
            f"diagnostics/registry_all.csv would have {len(registry_all)} "
            f"row(s), expected corpus_spec['registry_rows'] = "
            f"{corpus_spec['registry_rows']} (design.yaml corpus.registry_rows)."
        )
    if len(attempt_ledger) != corpus_spec["ledger_rows"]:
        raise ValueError(
            f"diagnostics/attempt_ledger.csv would have {len(attempt_ledger)} "
            f"row(s), expected corpus_spec['ledger_rows'] = "
            f"{corpus_spec['ledger_rows']} (design.yaml corpus.ledger_rows: "
            "every registry folder, classified from "
            "device_run_history.csv and the local .h5 files)."
        )
    # Every analysed launch of the ledger must have its 3 phases in the
    # manifest, so the two tables agree on which sessions exist.
    ledger_analysis_rows = [r for r in attempt_ledger if r.termination_cause == "completed_analysed"]
    manifest_folder_counts: dict[str, int] = {}
    for r in corpus_rows:
        manifest_folder_counts[r.folder_utc] = manifest_folder_counts.get(r.folder_utc, 0) + 1
    bad_labels = [
        r.measure_id for r in ledger_analysis_rows
        if manifest_folder_counts.get(r.folder_utc) != 3
    ]
    if bad_labels:
        raise ValueError(
            f"attempt_ledger completed_analysed row(s) not backed by exactly "
            f"3 manifest rows: {bad_labels} (every analysis session appears "
            "exactly 3 times in the manifest)."
        )

    return {
        "corpus": corpus_rows,
        "attempt_ledger": attempt_ledger,
        "registry_all": registry_all,
        "config": shared_config,
        "electrode_map": shared_map,
        "detector_version": shared_detector_version,
        "campaign_constants": shared_campaign_constants,
        "phase_tables": phase_tables,
        "session_meta": session_meta,
        "warnings": warnings,
    }


# write_outputs: the output files of `main()`. `build_manifest` works in
# memory, so it can be tested without an output directory.


def _manifest_dataframe(rows: Sequence[ManifestRow], *, h5_root: Path) -> pd.DataFrame:
    """The rows of `manifest.parquet`, with `termination` split into its three
    keys so that every column is a scalar, and `path` relative to `h5_root`
    so that the published manifest does not record where the files were."""
    return pd.DataFrame(
        [
            {
                "folder_utc": r.folder_utc,
                "path": str(r.path.relative_to(h5_root)),
                "file_hash_sha256": r.file_hash_sha256,
                "level": r.level,
                "measure_id": r.measure_id,
                "phase": r.phase,
                "phase_ordinal": r.phase_ordinal,
                "session_order": r.session_order,
                "physical_execution_id": r.physical_execution_id,
                "retry_of": r.retry_of,
                "execution_identity_provenance": r.execution_identity_provenance,
                "recording_duration_s": r.recording_duration_s,
                "phase_duration_s": r.phase_duration_s,
                "tail_s": r.tail_s,
                "final_game_state": r.termination["final_game_state"],
                "final_event_kind": r.termination["final_event_kind"],
                "termination_coherent": r.termination["coherent"],
                "div": r.div,
                "days_since_medium_change": r.days_since_medium_change,
                "days_since_medium_change_provenance": r.days_since_medium_change_provenance,
                "detector_version": r.detector_version,
                "analysis_code_hash": r.analysis_code_hash,
                "analysis_code_hash_source": r.analysis_code_hash_source,
                "git_commit": r.git_commit,
                "config_sha256": r.config_sha256,
                "cl_sdk_version": r.cl_sdk_version,
            }
            for r in rows
        ]
    )


def _phase_table_identity(pt: PhaseTables) -> dict:
    """The phase identity columns of a row of the per-phase tables
    (CODEBOOK.md), by which a later stage tells its session and phase."""
    return {
        "folder_utc": pt.folder_utc,
        "measure_id": pt.measure_id,
        "phase": pt.phase,
        "phase_ordinal": pt.phase_ordinal,
        "physical_execution_id": pt.physical_execution_id,
    }


def _events_dataframe(phase_tables: Sequence[PhaseTables]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {**_phase_table_identity(pt), "timestamp_s": timestamp_s, "channel": channel}
            for pt in phase_tables
            for timestamp_s, channel in pt.events
        ]
    )


def _stims_dataframe(phase_tables: Sequence[PhaseTables]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {**_phase_table_identity(pt), "timestamp_s": timestamp_s}
            for pt in phase_tables
            for timestamp_s in pt.stims
        ]
    )


def _identity_and_row_columns(
    phase_tables: Sequence[PhaseTables], rows_attr: str, field_names: Sequence[str]
) -> dict[str, Any]:
    """The columns of `_ticks_dataframe` and `_motor_regions_dataframe`, one
    array per column rather than one dict per row: the analysis files hold
    tens of millions of ticks, and a dict per row would take hours and tens
    of GB of memory.
    """
    import numpy as np  # imported here, as in `read_recording`

    counts = [len(getattr(pt, rows_attr)) for pt in phase_tables]
    columns: dict[str, Any] = {
        "folder_utc": np.repeat([pt.folder_utc for pt in phase_tables], counts),
        "measure_id": np.repeat([pt.measure_id for pt in phase_tables], counts),
        "phase": np.repeat([pt.phase for pt in phase_tables], counts),
        "phase_ordinal": np.repeat([pt.phase_ordinal for pt in phase_tables], counts),
        "physical_execution_id": np.repeat(
            [pt.physical_execution_id for pt in phase_tables], counts
        ),
    }
    all_rows = [row for pt in phase_tables for row in getattr(pt, rows_attr)]
    for name in field_names:
        columns[name] = [getattr(row, name) for row in all_rows]
    return columns


def _ticks_dataframe(phase_tables: Sequence[PhaseTables]) -> pd.DataFrame:
    return pd.DataFrame(
        _identity_and_row_columns(
            phase_tables,
            "ticks",
            (
                "timestamp_s",
                "game_state",
                "ball_y",
                "paddle_y_raw",
                "paddle_centre_y",
                # Provenance only, never a metric source (design.yaml
                # motor.forbidden_source).
                "paddle_y_vel_px_per_frame",
                "expected_hit_pos_y_px",
            ),
        )
    )


def _game_events_dataframe(phase_tables: Sequence[PhaseTables]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                **_phase_table_identity(pt),
                "timestamp_s": event.timestamp_s,
                "kind": event.kind,
                "ball_y": event.ball_y,
                "paddle_y_raw": event.paddle_y_raw,
                "paddle_centre_y": event.paddle_centre_y,
                # Kept so that the interception error can be computed
                # without a second extraction.
                "expected_hit_pos_y_px": event.expected_hit_pos_y_px,
            }
            for pt in phase_tables
            for event in pt.game_events
        ]
    )


def _motor_regions_dataframe(phase_tables: Sequence[PhaseTables]) -> pd.DataFrame:
    """`motor_regions.parquet`: the activity of the up and down regions and
    the decoded paddle command at every tick, with timestamps in seconds.
    s07 needs it, and no stage other than s01 reads `.h5` files."""
    return pd.DataFrame(
        _identity_and_row_columns(
            phase_tables,
            "motor_regions",
            (
                "timestamp_s",
                "down_region_spikes_sums",
                "down_region_spikes_means",
                "up_region_spikes_sums",
                "up_region_spikes_means",
                "paddle_action_down_value",
                "paddle_action_down_gain",
                "paddle_action_down_recovery",
                "paddle_action_down_paddle_tracking",
                "paddle_action_down_paddle_gain",
                "paddle_action_up_value",
                "paddle_action_up_gain",
                "paddle_action_up_recovery",
                "paddle_action_up_paddle_tracking",
                "paddle_action_up_paddle_gain",
                "paddle_action_max_gain",
                "paddle_action_min_gain",
            ),
        )
    )


def _attempt_ledger_dataframe(rows: Sequence[AttemptLedgerRow]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "folder_utc": r.folder_utc,
                "launch_utc": r.launch_utc,
                "session_day_utc": r.session_day_utc,
                "measure_id": r.measure_id,
                "level": r.level,
                "protocol_launch": r.protocol_launch,
                "console_status": r.console_status,
                "console_duration_s": r.console_duration_s,
                "timeout_s": r.timeout_s,
                "n_h5_store": r.n_h5_store,
                "n_h5_device": r.n_h5_device,
                "phase_duration_s_G1": r.phase_duration_s_G1,
                "phase_duration_s_Rest": r.phase_duration_s_Rest,
                "phase_duration_s_G2": r.phase_duration_s_G2,
                "tail_s_G1": r.tail_s_G1,
                "tail_s_Rest": r.tail_s_Rest,
                "tail_s_G2": r.tail_s_G2,
                "killed_phase": r.killed_phase,
                "session_day_outcome": r.session_day_outcome,
                "termination_cause": r.termination_cause,
                "termination_cause_source": r.termination_cause_source,
                "relaunch_of": r.relaunch_of,
                "note": r.note,
            }
            for r in rows
        ]
    )


def write_outputs(manifest_result: dict, *, output_dir: Path, h5_root: Path) -> None:
    """Write the result of `build_manifest` under `output_dir`: the tables
    listed in the module docstring. Paths are written relative to `h5_root`,
    and session_meta.json with `default=str` for the values `json` cannot
    serialise (numpy scalars in `attrs`).

    The later stages trust the tables beside a manifest written by this
    code, so the manifest is removed first and written last: a run that
    stops halfway leaves no manifest, and no stage runs on a mix of new and
    old tables.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = output_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.parquet"
    manifest_path.unlink(missing_ok=True)

    phase_tables = manifest_result["phase_tables"]
    _events_dataframe(phase_tables).to_parquet(output_dir / "events.parquet", index=False)
    _stims_dataframe(phase_tables).to_parquet(output_dir / "stims.parquet", index=False)
    _ticks_dataframe(phase_tables).to_parquet(output_dir / "ticks.parquet", index=False)
    _game_events_dataframe(phase_tables).to_parquet(output_dir / "game_events.parquet", index=False)
    _motor_regions_dataframe(phase_tables).to_parquet(output_dir / "motor_regions.parquet", index=False)

    _attempt_ledger_dataframe(manifest_result["attempt_ledger"]).to_csv(
        diagnostics_dir / "attempt_ledger.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(manifest_result["registry_all"]).to_csv(diagnostics_dir / "registry_all.csv", index=False, lineterminator="\n")

    session_meta_relative = {
        str(Path(path_key).relative_to(h5_root)): entry
        for path_key, entry in manifest_result["session_meta"].items()
    }
    with (output_dir / "session_meta.json").open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(session_meta_relative, fh, indent=2, sort_keys=True, default=str)

    _manifest_dataframe(manifest_result["corpus"], h5_root=h5_root).to_parquet(manifest_path, index=False)


def main() -> None:
    """Run as `python cl1/s01_extract.py`, with no arguments. Reads
    design.yaml, finds every `.h5` under this machine's `h5_root`
    (`paths.local.yaml`), builds the manifest and writes the output files to
    `_DEFAULT_OUTPUT_DIR`.
    """
    h5_root = _load_h5_root()
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    paths, out_of_campaign = _split_paths_by_campaign(
        sorted(h5_root.glob("*/*.h5")), corpus_spec=design["corpus"]
    )
    if out_of_campaign:
        print(
            f"Left out {len(out_of_campaign)} recording folder(s) dated outside the campaign "
            f"{design['corpus']['campaign_dates_utc']} (design.yaml corpus.out_of_campaign_folders): "
            f"{out_of_campaign}"
        )
    if not paths:
        raise FileNotFoundError(
            f"No .h5 files found under {h5_root}: design.yaml corpus.files expects "
            f"{design['corpus']['files']} analysis recordings."
        )

    # Progress line on stdout, overwritten in place. It counts the analysis
    # files only: build_manifest reads no other `.h5` file for the manifest.
    registry_rows = _read_registry(_DEFAULT_REGISTRY_PATH)
    _assert_registry_within_campaign(registry_rows, corpus_spec=design["corpus"])
    analysis_folders = {row.folder_utc for row in registry_rows if row.level == "analysis"}
    total_to_process = sum(1 for p in paths if _folder_utc_from_path(p) in analysis_folders)
    processed = 0

    def _report_progress(path: Path) -> None:
        nonlocal processed
        processed += 1
        print(f"\r[{processed:>3}/{total_to_process}] {path.name}", end="", flush=True)

    analysis_code_hash, analysis_code_hash_source = _compute_analysis_code_hash(
        script_paths=_DEFAULT_ANALYSIS_SCRIPT_PATHS
    )
    git_commit = _current_git_commit(repo_root=_DEFAULT_REPO_ROOT)
    config_sha256 = hashlib.sha256(_DEFAULT_DESIGN_YAML_PATH.read_bytes()).hexdigest()
    cl_sdk_version = _installed_cl_sdk_version()

    device_run_history_rows = _read_device_run_history(_DEFAULT_DEVICE_RUN_HISTORY_PATH)
    n_h5_device_by_folder = _read_n_h5_device(_DEFAULT_DEVICE_CONSOLE_LISTING_PATH)
    _assert_console_listing_covers_registry(n_h5_device_by_folder, registry_rows)

    manifest_result = build_manifest(
        paths,
        _DEFAULT_REGISTRY_PATH,
        expected_channels=design["neural"]["channels"],
        corpus_spec=design["corpus"],
        div_anchor=design["cohort"]["div_anchor"],
        medium_change_rule=design["cohort"]["medium_change_rule"],
        medium_change_confirmed=design["cohort"]["medium_change_confirmed"],
        local_timezone=design["cohort"]["local_timezone"],
        analysis_code_hash=analysis_code_hash,
        analysis_code_hash_source=analysis_code_hash_source,
        git_commit=git_commit,
        config_sha256=config_sha256,
        cl_sdk_version=cl_sdk_version,
        h5_root=h5_root,
        device_run_history_rows=device_run_history_rows,
        analysis_window_s=float(design["windows"]["analysis_window_s"]),
        n_h5_device_by_folder=n_h5_device_by_folder,
        on_file_processed=_report_progress,
    )
    print()  # move past the overwritten progress line

    for warning in manifest_result["warnings"]:
        print(f"WARNING: {warning}")

    write_outputs(manifest_result, output_dir=_DEFAULT_OUTPUT_DIR, h5_root=h5_root)

    print(
        f"Wrote {len(manifest_result['corpus'])} analysis manifest row(s), "
        f"{len(manifest_result['attempt_ledger'])}-row attempt_ledger.csv, "
        f"{len(manifest_result['registry_all'])}-row registry_all.csv to "
        f"{_DEFAULT_OUTPUT_DIR}."
    )


# Launches stopped by the run-time limit: descriptive only, outside the
# analysis set. Nothing here touches manifest.parquet or long.csv.
#
# This section reads `.h5` files, and only s01_extract.py may import `cl`,
# so it lives here. It runs as
# `python cl1/s01_extract.py --time-limited-launches` or
# `--lock-characterisation`, after `main()`: both choose their launches from
# the attempt ledger that `main()` writes. `main()` uses only
# `_read_one_time_limited_phase` and `_payloads_by_phase`, for the ledger.


def _read_attempt_ledger_rows(path: Path) -> list[dict[str, str]]:
    """The rows of `diagnostics/attempt_ledger.csv`, as text. Raises
    `FileNotFoundError` when `main()` has not written it yet, and
    `ValueError` when it has no rows or lacks a column read here."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run `python cl1/s01_extract.py` first, which writes the attempt ledger."
        )
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    columns = reader.fieldnames or []
    missing = [c for c in ("folder_utc", "termination_cause", "session_day_outcome") if c not in columns]
    if missing or not rows:
        raise ValueError(
            f"{path}: {len(rows)} rows, missing columns {missing}. "
            "Run `python cl1/s01_extract.py` again, which writes the attempt ledger."
        )
    return rows


def _rows_table(rows: list[dict], columns: Sequence[str]) -> pd.DataFrame:
    """The rows as a table. With no rows, an empty table with these columns,
    so that the CSV still has its header."""
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(columns))


def _time_limited_folders(ledger_rows: Sequence[dict[str, str]]) -> list[str]:
    """The launches stopped by the run-time limit (`termination_cause`
    `run_time_limit_*`), in folder order."""
    return sorted(r["folder_utc"] for r in ledger_rows if r["termination_cause"].startswith("run_time_limit_"))


def _lock_characterisation_folders(ledger_rows: Sequence[dict[str, str]]) -> list[str]:
    """The launches stopped by the run-time limit on a session-day not
    completed, in folder order. A launch relaunched the same day by a launch
    that completed is left out."""
    return sorted(
        r["folder_utc"]
        for r in ledger_rows
        if r["termination_cause"].startswith("run_time_limit_") and r["session_day_outcome"] == "not_completed"
    )


@dataclass(frozen=True)
class TimeLimitedPhaseRow:
    """One row of `diagnostics/time_limited_launches.csv`: one launch and
    phase."""

    folder_utc: str
    phase: str | None
    session_index: int | None
    readable_status: str  # "readable" | "truncated" | "unreadable"
    read_error: str | None
    duration_s: float | None
    n_hit: int | None
    n_miss: int | None
    n_miss_after_2700s: int | None
    t_last_miss_rel_s: float | None
    open_rally_duration_s: float | None
    open_rally_n_hits: int | None
    stereotypy_window: str  # "final_open_rally" | "tail_gt_<long_tail_s>s" | "not_applicable"
    stereotypy_na_reason: str | None
    paddle_immobile_fraction: float | None
    paddle_immobile_max_run_s: float | None
    ball_impact_max_run: int | None
    endstop_fraction: float | None
    endstop_which: str | None


def _same_position_runs_time_limited(impacts: Sequence[float], tol: float) -> int:
    """Same rule as `cl1.s03_qc.same_position_runs`: the longest run of
    impacts within `tol` (inclusive) of the run's first impact, from any
    starting impact; MISS rows are already removed from `impacts`.
    Duplicated, since a stage never imports another stage."""
    n = len(impacts)
    if n == 0:
        return 0
    best = 1
    for i in range(n):
        if n - i <= best:
            break
        anchor = impacts[i]
        j = i + 1
        while j < n and abs(impacts[j] - anchor) <= tol:
            j += 1
        best = max(best, j - i)
    return best


def _tick_immobility_time_limited(
    times: Sequence[float], positions: Sequence[float], *, min_episode_ticks: int
) -> tuple[float, float]:
    """`(immobile_max_run_s, immobile_fraction)` of a stretch of ticks, by the
    rule of `cl1.s07_paddle_diagnostics.tick_immobility` (`min_episode_ticks`
    is design.yaml `qc.long_dwell.min_episode_ticks`). Copied, since a stage
    does not import another, and a unit test compares the two."""
    n = len(positions)
    if n == 0:
        return 0.0, float("nan")
    max_dwell = 0.0
    total_dwell = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and positions[j] == positions[i]:
            j += 1
        if j - i >= min_episode_ticks:
            dwell = times[j - 1] - times[i]
            max_dwell = max(max_dwell, dwell)
            total_dwell += dwell
        i = j
    phase_span = times[-1] - times[0] if n > 1 else 0.0
    fraction = total_dwell / phase_span if phase_span > 0 else float("nan")
    return max_dwell, fraction


def _endstop_summary_time_limited(paddle_y_raw: Sequence[float], *, low: float, high: float) -> tuple[float, str]:
    """Same rule as `cl1.s07_paddle_diagnostics.endstop_summary`: the share
    of HITs with the paddle exactly at one of the two end stops. Duplicated,
    since a stage never imports another stage."""
    n = len(paddle_y_raw)
    if n == 0:
        return float("nan"), "none"
    n_low = sum(1 for v in paddle_y_raw if v == low)
    n_high = sum(1 for v in paddle_y_raw if v == high)
    fraction = float(n_low + n_high) / n
    if n_low == 0 and n_high == 0:
        which = "none"
    elif n_low > 0 and n_high > 0:
        which = "both"
    else:
        which = str(int(low)) if n_low > n_high else str(int(high))
    return fraction, which


def _open_rally_at_end(events: Sequence[GameEvent]) -> tuple[float | None, int]:
    """The rally still under way when the file ends: the HITs after the last
    MISS. Same counting as `cl1.s02_behaviour.segment_rallies`, which drops
    that trailing streak. Returns `(t_first_hit_s, n_hits)`, or `(None, 0)`
    when the phase ends on a MISS or has no HIT after the last MISS."""
    n_hits = 0
    t_first_hit: float | None = None
    for event in events:
        if event.kind == "HIT":
            if n_hits == 0:
                t_first_hit = event.timestamp_s
            n_hits += 1
        else:  # MISS closes any accumulated streak
            n_hits = 0
            t_first_hit = None
    return t_first_hit, n_hits


def _payloads_by_phase(folder_utc: str, payloads: Sequence[dict]) -> dict[str, dict]:
    """The phases read from one launch outside the analysis set, by phase
    name. A phase found in two files stops the run: one would silently
    replace the other."""
    by_phase: dict[str, dict] = {}
    for payload in payloads:
        if payload["phase"] in by_phase:
            raise ValueError(f"{folder_utc}: two .h5 files hold phase {payload['phase']}.")
        by_phase[payload["phase"]] = payload
    return by_phase


def _read_one_time_limited_phase(
    path: Path, *, expected_channels: dict
) -> tuple[str, str | None, dict | None]:
    """Open one `.h5` file through the SDK and classify whether it can be
    read, without repair. Returns `(readable_status, read_error, payload)`.
    `payload` is `None` unless the file is readable, and then holds `phase`,
    `ticks`, `events`, `session_index`, `max_game_time_s`, `timeout_s` and
    `update_frequency_hz`.

    "unreadable" if reading the file, checking it or building its ticks and
    events raises (any exception, recorded whatever it is), "truncated" if no
    gamestate tick is decoded, "readable" otherwise. `max_game_time_s`,
    `timeout_s` and `update_frequency_hz` are read after that step, so a
    missing key raises `KeyError` and stops the run instead of giving
    "unreadable".
    """
    try:
        spikes_raw, stims_raw, ticks_raw, attrs, motor_regions_raw = read_recording(path)
        if not ticks_raw:
            return "truncated", "zero gamestate ticks decoded", None
        timestamps = resolve_timestamps(
            attrs,
            spikes_timestamps=spikes_raw.timestamp,
            stims_timestamps=stims_raw.timestamp,
            gamestate_timestamps=[t for t, _ in ticks_raw],
            motor_regions_timestamps=[t for t, _ in motor_regions_raw],
        )
        phase = phase_identity(attrs)
        introspection = introspection_asserts(attrs, ticks_raw, expected_channels=expected_channels)
        ticks = _build_gamestate_ticks(
            ticks_raw,
            timestamps=timestamps,
            ball_y_key=introspection["ball_y_key"],
            paddle_y_raw_key=introspection["paddle_y_raw_key"],
            paddle_height_key=introspection["paddle_height_key"],
            expected_hit_pos_key=introspection["expected_hit_pos_key"],
            paddle_y_vel_key=introspection["paddle_y_vel_key"],
        )
        if not ticks:
            return "truncated", "zero gamestate ticks after normalization", None
        events = extract_game_events(ticks)
    except Exception as exc:  # noqa: BLE001 - readability classification is the point, not a re-raise site
        return "unreadable", f"{type(exc).__name__}: {exc}", None

    max_game_time_s, timeout_s = _extract_max_game_time_and_timeout_s(attrs)
    return (
        "readable",
        None,
        {
            "phase": phase,
            "ticks": ticks,
            "events": events,
            "session_index": attrs["application"]["session_index"],
            "max_game_time_s": max_game_time_s,
            "timeout_s": timeout_s,
            "update_frequency_hz": float(attrs["application"]["config"]["update_frequency_hz"]),
        },
    )


def _time_limited_phase_row(
    folder_utc: str,
    readable_status: str,
    read_error: str | None,
    payload: dict | None,
    *,
    analysis_window_s: float,
    tol_px: float,
    endstop_low: float,
    endstop_high: float,
    long_tail_threshold_s: float,
    min_episode_ticks: int,
) -> TimeLimitedPhaseRow:
    """Build one `diagnostics/time_limited_launches.csv` row from a phase
    already read by `_read_one_time_limited_phase`. The caller reads each
    file once and reuses the result for the long-format table too: these
    files reach about 22 GB."""
    if readable_status != "readable":
        return TimeLimitedPhaseRow(
            folder_utc=folder_utc, phase=None, session_index=None,
            readable_status=readable_status, read_error=read_error,
            duration_s=None, n_hit=None, n_miss=None, n_miss_after_2700s=None,
            t_last_miss_rel_s=None, open_rally_duration_s=None, open_rally_n_hits=None,
            stereotypy_window="not_applicable", stereotypy_na_reason=readable_status,
            paddle_immobile_fraction=None, paddle_immobile_max_run_s=None,
            ball_impact_max_run=None, endstop_fraction=None, endstop_which=None,
        )

    phase = payload["phase"]
    ticks = payload["ticks"]
    events = payload["events"]
    session_index = payload["session_index"]
    t0 = ticks[0].timestamp_s
    t_last = ticks[-1].timestamp_s
    duration_s = t_last - t0

    n_hit = sum(1 for e in events if e.kind == "HIT")
    n_miss = sum(1 for e in events if e.kind == "MISS")
    n_miss_after_2700s = sum(
        1 for e in events if e.kind == "MISS" and (e.timestamp_s - t0) >= analysis_window_s
    )
    miss_ts_rel = [e.timestamp_s - t0 for e in events if e.kind == "MISS"]
    t_last_miss_rel_s = max(miss_ts_rel) if miss_ts_rel else None

    t_first_open_hit, open_n_hits = _open_rally_at_end(events)
    open_rally_duration_s = (t_last - t_first_open_hit) if t_first_open_hit is not None else None

    # The window described is the open rally at the end of G2, or the tail of
    # G1 or REST beyond the analysis window when it is longer than
    # `long_tail_threshold_s` (design.yaml `windows.long_tail_s`). Otherwise
    # there is none.
    window_bounds: tuple[float, float] | None
    if phase == "G2":
        if t_first_open_hit is not None:
            window_bounds = (t_first_open_hit, t_last)
            stereotypy_window, stereotypy_na_reason = "final_open_rally", None
        else:
            window_bounds = None
            stereotypy_window, stereotypy_na_reason = "not_applicable", "no_open_rally"
    else:  # G1, REST
        tail_s = duration_s - analysis_window_s if duration_s >= analysis_window_s else None
        if tail_s is not None and tail_s > long_tail_threshold_s:
            window_bounds = (t0 + analysis_window_s, t_last)
            stereotypy_window, stereotypy_na_reason = f"tail_gt_{long_tail_threshold_s:g}s", None
        else:
            window_bounds = None
            stereotypy_window = "not_applicable"
            stereotypy_na_reason = "no_tail" if tail_s is None else f"tail_le_{long_tail_threshold_s:g}s"

    if window_bounds is None:
        paddle_immobile_fraction = paddle_immobile_max_run_s = None
        ball_impact_max_run = None
        endstop_fraction = endstop_which = None
    else:
        w_lo, w_hi = window_bounds
        window_ticks = [t for t in ticks if w_lo <= t.timestamp_s <= w_hi]
        window_hits = [e for e in events if e.kind == "HIT" and w_lo <= e.timestamp_s <= w_hi]
        if window_ticks:
            paddle_immobile_max_run_s, paddle_immobile_fraction = _tick_immobility_time_limited(
                [t.timestamp_s for t in window_ticks], [t.paddle_centre_y for t in window_ticks],
                min_episode_ticks=min_episode_ticks,
            )
        else:
            paddle_immobile_max_run_s = paddle_immobile_fraction = float("nan")
        if window_hits:
            ball_impact_max_run = _same_position_runs_time_limited(
                [h.ball_y for h in window_hits], tol_px
            )
            endstop_fraction, endstop_which = _endstop_summary_time_limited(
                [h.paddle_y_raw for h in window_hits], low=endstop_low, high=endstop_high,
            )
        else:
            ball_impact_max_run = 0
            endstop_fraction, endstop_which = float("nan"), "none"

    return TimeLimitedPhaseRow(
        folder_utc=folder_utc, phase=phase, session_index=session_index,
        readable_status=readable_status, read_error=read_error,
        duration_s=duration_s, n_hit=n_hit, n_miss=n_miss,
        n_miss_after_2700s=n_miss_after_2700s, t_last_miss_rel_s=t_last_miss_rel_s,
        open_rally_duration_s=open_rally_duration_s, open_rally_n_hits=open_n_hits,
        stereotypy_window=stereotypy_window, stereotypy_na_reason=stereotypy_na_reason,
        paddle_immobile_fraction=paddle_immobile_fraction,
        paddle_immobile_max_run_s=paddle_immobile_max_run_s,
        ball_impact_max_run=ball_impact_max_run,
        endstop_fraction=endstop_fraction, endstop_which=endstop_which,
    )


@dataclass(frozen=True)
class _TimeLimitedRally:
    """Same as `cl1.s02_behaviour.Rally`, duplicated since a stage never
    imports another stage."""

    t_start_s: float
    t_end_s: float
    n_hits: int

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s


def _segment_rallies_time_limited(events: Sequence[GameEvent]) -> list["_TimeLimitedRally"]:
    """Same rule as `cl1.s02_behaviour.segment_rallies`: a rally is a run of
    HITs closed by one MISS, and a trailing run of HITs with no MISS is
    dropped. Duplicated, since a stage never imports another stage."""
    rallies: list[_TimeLimitedRally] = []
    n_hits = 0
    t_first_hit: float | None = None
    for event in events:
        if event.kind == "HIT":
            if n_hits == 0:
                t_first_hit = event.timestamp_s
            n_hits += 1
        else:  # MISS
            t_start = t_first_hit if n_hits > 0 else event.timestamp_s
            rallies.append(_TimeLimitedRally(t_start_s=t_start, t_end_s=event.timestamp_s, n_hits=n_hits))
            n_hits = 0
            t_first_hit = None
    return rallies


def _windows_time_limited(
    t0: float, *, analysis_window_s: float, t1: Sequence[float], t2: Sequence[float]
) -> dict[str, tuple[float, float]]:
    """Same as `cl1.s02_behaviour.windows`: fixed offsets from `t0`,
    half-open."""
    return {
        "full": (t0, t0 + analysis_window_s),
        "T1": (t0 + t1[0], t0 + t1[1]),
        "T2": (t0 + t2[0], t0 + t2[1]),
    }


def _metric_hit_miss_time_limited(rallies: Sequence[_TimeLimitedRally]) -> float:
    """Same as `cl1.s02_behaviour.metric_hit_miss`."""
    n_miss = len(rallies)
    if n_miss == 0:
        return math.nan
    return sum(r.n_hits for r in rallies) / n_miss


def _metric_longest_rally_time_limited(rallies: Sequence[_TimeLimitedRally]) -> float:
    """Same as `cl1.s02_behaviour.metric_longest_rally`."""
    if not rallies:
        return math.nan
    return float(max(r.n_hits for r in rallies))


def _metric_ace_ratio_time_limited(rallies: Sequence[_TimeLimitedRally], *, ace_max_hits: int) -> float:
    """Same as `cl1.s02_behaviour.metric_ace_ratio`."""
    n_miss = len(rallies)
    if n_miss == 0:
        return math.nan
    n_ace = sum(1 for r in rallies if r.n_hits <= ace_max_hits)
    return n_ace / n_miss


# The columns of the rows of `_time_limited_long_rows`, for the header of an
# empty diagnostics/time_limited_launches_long.csv.
_TIME_LIMITED_LONG_COLUMNS = (
    "folder_utc", "phase", "phase_ordinal", "window", "metric", "value", "n_rally", "na_reason", "T_valid_s",
)


def _time_limited_long_rows(
    folder_utc: str,
    phase_payloads: dict[str, dict],
    *,
    analysis_window_s: float,
    t1_bounds: Sequence[float],
    t2_bounds: Sequence[float],
    ace_max_hits: int,
) -> list[dict]:
    """The long-format behaviour rows of a launch whose three phases cover the
    analysis window, as `cl1.s02_behaviour.assemble_behaviour_tables` builds
    them for the analysis sessions (three metrics x three windows), for
    `diagnostics/time_limited_launches_long.csv`, not `long.csv`."""
    metric_fns = {
        "hit_miss": _metric_hit_miss_time_limited,
        "longest_rally": _metric_longest_rally_time_limited,
        "ace_ratio": partial(_metric_ace_ratio_time_limited, ace_max_hits=ace_max_hits),
    }
    rows: list[dict] = []
    for phase, payload in phase_payloads.items():
        ticks = payload["ticks"]
        events = payload["events"]
        t0 = ticks[0].timestamp_s
        rallies = _segment_rallies_time_limited(events)
        phase_windows = _windows_time_limited(
            t0, analysis_window_s=analysis_window_s, t1=t1_bounds, t2=t2_bounds
        )
        for window_name, (w_lo, w_hi) in phase_windows.items():
            window_rallies = [r for r in rallies if w_lo <= r.t_start_s < w_hi]
            n_rally = len(window_rallies)
            na_reason = "n_rally_0" if n_rally == 0 else None
            for metric_name, metric_fn in metric_fns.items():
                rows.append(
                    {
                        "folder_utc": folder_utc,
                        "phase": phase,
                        "phase_ordinal": payload["session_index"],
                        "window": window_name,
                        "metric": metric_name,
                        "value": metric_fn(window_rallies),
                        "n_rally": n_rally,
                        "na_reason": na_reason,
                        "T_valid_s": analysis_window_s,
                    }
                )
    return rows


def main_time_limited_launches() -> None:
    """Run as `python cl1/s01_extract.py --time-limited-launches`, after
    `main()`, whose output it leaves alone. Writes
    `diagnostics/time_limited_launches.csv`, one row per phase of each launch
    stopped by the run-time limit (`_time_limited_folders` of
    attempt_ledger.csv), and `diagnostics/time_limited_launches_long.csv` for
    the launches whose three phases cover the analysis window. Stops if a
    folder does not have three `.h5` files.
    """
    h5_root = _load_h5_root()
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    time_limited_folders = _time_limited_folders(
        _read_attempt_ledger_rows(_DEFAULT_OUTPUT_DIR / "diagnostics" / "attempt_ledger.csv")
    )

    expected_channels = design["neural"]["channels"]
    analysis_window_s = float(design["windows"]["analysis_window_s"])
    t1_bounds = design["windows"]["t1"]
    t2_bounds = design["windows"]["t2"]
    ace_max_hits = int(design["behaviour"]["ace_max_hits"])
    tol_px = float(design["qc"]["ball_qc"]["tol_px"])
    endstop_low, endstop_high = design["qc"]["paddle_plateau"]["endstop_positions_px"]
    long_tail_threshold_s = float(design["windows"]["long_tail_s"])
    min_episode_ticks = int(design["qc"]["long_dwell"]["min_episode_ticks"])

    diagnostics_dir = _DEFAULT_OUTPUT_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[TimeLimitedPhaseRow] = []
    complete_payloads: dict[str, dict[str, dict]] = {}
    for folder_utc in time_limited_folders:
        paths = sorted((h5_root / folder_utc).glob("*.h5"))
        if len(paths) != 3:
            raise ValueError(f"{folder_utc}: {len(paths)} .h5 files, expected one per phase (3).")
        readable_payloads = []
        for path in paths:
            readable_status, read_error, payload = _read_one_time_limited_phase(
                path, expected_channels=expected_channels
            )
            row = _time_limited_phase_row(
                folder_utc, readable_status, read_error, payload,
                analysis_window_s=analysis_window_s,
                tol_px=tol_px, endstop_low=endstop_low, endstop_high=endstop_high,
                long_tail_threshold_s=long_tail_threshold_s,
                min_episode_ticks=min_episode_ticks,
            )
            all_rows.append(row)
            if readable_status == "readable":
                readable_payloads.append(payload)
        folder_payloads = _payloads_by_phase(folder_utc, readable_payloads)

        all_three_complete = (
            len(folder_payloads) == 3
            and all(
                folder_payloads[p]["ticks"][-1].timestamp_s - folder_payloads[p]["ticks"][0].timestamp_s
                >= analysis_window_s
                for p in ("G1", "REST", "G2")
            )
        )
        if all_three_complete:
            complete_payloads[folder_utc] = folder_payloads

    main_df = _rows_table([vars(r) for r in all_rows], [f.name for f in fields(TimeLimitedPhaseRow)])
    main_path = diagnostics_dir / "time_limited_launches.csv"
    main_df.to_csv(main_path, index=False, lineterminator="\n")
    print(f"s01_extract (time-limited launches): wrote {len(main_df)}-row {main_path}.")

    long_rows: list[dict] = []
    for folder_utc, folder_payloads in complete_payloads.items():
        long_rows.extend(
            _time_limited_long_rows(
                folder_utc, folder_payloads,
                analysis_window_s=analysis_window_s, t1_bounds=t1_bounds, t2_bounds=t2_bounds,
                ace_max_hits=ace_max_hits,
            )
        )
    long_path = diagnostics_dir / "time_limited_launches_long.csv"
    _rows_table(long_rows, _TIME_LIMITED_LONG_COLUMNS).to_csv(long_path, index=False, lineterminator="\n")
    print(
        f"s01_extract (time-limited launches): wrote {len(long_rows)}-row {long_path} "
        f"({len(complete_payloads)}/{len(time_limited_folders)} triplets with all three windows complete)."
    )


@dataclass(frozen=True)
class LockCharacterisationRow:
    """One row of `diagnostics/lock_characterisation.csv`: one phase of a
    launch of `_lock_characterisation_folders`. Four conditions describe
    whether the phase ends because the rally locked on one point: the
    gamestate runs to the end (`tick_coverage`, `max_tick_gap_s`), the last
    event is not a MISS (`last_event_is_miss`), the paddle is at one position
    at every HIT of the final rally (`terminal_paddle_y_n_unique`) and the
    launch ends at its run-time limit (`run_end_minus_timeout_s`). Nothing
    here enters an analysis set."""

    folder_utc: str
    session_day_utc: str
    phase: str | None
    phase_duration_s: float | None
    tick_coverage: float | None
    """`n_tick / (phase_duration_s * update_frequency_hz)`: whether the
    gamestate stream runs to the end of the phase."""
    max_tick_gap_s: float | None
    """The largest gap between consecutive gamestate ticks."""
    last_event_is_miss: bool | None
    """Whether the last game event of the phase is a MISS; `False` means the
    phase was closed during a rally."""
    t_last_miss_s: float | None
    terminal_exchange_s: float | None
    terminal_paddle_y_n_unique: int | None
    run_end_minus_timeout_s: float | None
    """The three phase durations of the launch summed, minus its
    `timeout_s`; the same value on the launch's three rows."""
    na_reason: str | None


def _lock_characterisation_row(
    folder_utc: str,
    readable_status: str,
    read_error: str | None,
    payload: dict | None,
    *,
    run_end_minus_timeout_s: float | None,
) -> LockCharacterisationRow:
    """One `lock_characterisation.csv` row from a phase read by
    `_read_one_time_limited_phase`. `run_end_minus_timeout_s` needs the three
    phases, so the caller computes it. `terminal_exchange_s` is the time from
    the last MISS to the end of the phase, and `terminal_paddle_y_n_unique`
    the number of distinct `paddle_centre_y` values at the HITs after it
    (zero is a count, not a missing value). The same count of `ball_y` would
    equal the number of HITs, since its values carry decimals and do not
    repeat. `na_reason` says why the columns anchored on the last MISS are
    empty: an unreadable or truncated file, or a phase with no game event or
    no MISS."""
    session_day_utc = folder_utc[:10]
    if readable_status != "readable":
        return LockCharacterisationRow(
            folder_utc=folder_utc, session_day_utc=session_day_utc, phase=None,
            phase_duration_s=None, tick_coverage=None, max_tick_gap_s=None,
            last_event_is_miss=None, t_last_miss_s=None, terminal_exchange_s=None,
            terminal_paddle_y_n_unique=None,
            run_end_minus_timeout_s=None, na_reason=readable_status,
        )

    phase = payload["phase"]
    ticks = payload["ticks"]
    events = payload["events"]
    t0 = ticks[0].timestamp_s
    t_last = ticks[-1].timestamp_s
    phase_duration_s = t_last - t0

    tick_coverage = len(ticks) / (phase_duration_s * payload["update_frequency_hz"])
    max_tick_gap_s = max(b.timestamp_s - a.timestamp_s for a, b in zip(ticks, ticks[1:]))

    if not events:
        return LockCharacterisationRow(
            folder_utc=folder_utc, session_day_utc=session_day_utc, phase=phase,
            phase_duration_s=phase_duration_s, tick_coverage=tick_coverage,
            max_tick_gap_s=max_tick_gap_s, last_event_is_miss=None,
            t_last_miss_s=None, terminal_exchange_s=None,
            terminal_paddle_y_n_unique=None,
            run_end_minus_timeout_s=run_end_minus_timeout_s, na_reason="no_game_events_in_phase",
        )
    last_event_is_miss = events[-1].kind == "MISS"

    miss_ts_rel = [e.timestamp_s - t0 for e in events if e.kind == "MISS"]
    if not miss_ts_rel:
        return LockCharacterisationRow(
            folder_utc=folder_utc, session_day_utc=session_day_utc, phase=phase,
            phase_duration_s=phase_duration_s, tick_coverage=tick_coverage,
            max_tick_gap_s=max_tick_gap_s, last_event_is_miss=last_event_is_miss,
            t_last_miss_s=None, terminal_exchange_s=None,
            terminal_paddle_y_n_unique=None,
            run_end_minus_timeout_s=run_end_minus_timeout_s, na_reason="no_miss_in_phase",
        )
    t_last_miss_s = max(miss_ts_rel)
    terminal_exchange_s = phase_duration_s - t_last_miss_s

    terminal_hits = [e for e in events if e.kind == "HIT" and (e.timestamp_s - t0) > t_last_miss_s]
    terminal_paddle_y_n_unique = len({h.paddle_centre_y for h in terminal_hits})

    return LockCharacterisationRow(
        folder_utc=folder_utc, session_day_utc=session_day_utc, phase=phase,
        phase_duration_s=phase_duration_s, tick_coverage=tick_coverage,
        max_tick_gap_s=max_tick_gap_s, last_event_is_miss=last_event_is_miss,
        t_last_miss_s=t_last_miss_s, terminal_exchange_s=terminal_exchange_s,
        terminal_paddle_y_n_unique=terminal_paddle_y_n_unique,
        run_end_minus_timeout_s=run_end_minus_timeout_s, na_reason=None,
    )


def main_lock_characterisation() -> None:
    """Run as `python cl1/s01_extract.py --lock-characterisation`, after
    `main()`, whose output it leaves alone. Writes
    `diagnostics/lock_characterisation.csv`, one row per phase of each launch
    of `_lock_characterisation_folders` (attempt_ledger.csv). Stops unless
    the three phases of each launch are readable and agree on `timeout_s`."""
    h5_root = _load_h5_root()
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    lock_folders = _lock_characterisation_folders(
        _read_attempt_ledger_rows(_DEFAULT_OUTPUT_DIR / "diagnostics" / "attempt_ledger.csv")
    )

    expected_channels = design["neural"]["channels"]

    diagnostics_dir = _DEFAULT_OUTPUT_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    rows: list[LockCharacterisationRow] = []
    for folder_utc in lock_folders:
        paths = sorted((h5_root / folder_utc).glob("*.h5"))
        reads = [
            (path, *_read_one_time_limited_phase(path, expected_channels=expected_channels))
            for path in paths
        ]

        # run_end_minus_timeout_s needs the three phase durations and the
        # launch's timeout_s, so it is computed once per launch, from its
        # three phase files.
        readable_payloads = [payload for _, status, _, payload in reads if status == "readable"]
        _payloads_by_phase(folder_utc, readable_payloads)
        if len(readable_payloads) != 3:
            raise ValueError(
                f"{folder_utc}: only {len(readable_payloads)}/3 phases readable - "
                "run_end_minus_timeout_s cannot be computed without the "
                "missing phase's duration."
            )
        timeout_s_values = {p["timeout_s"] for p in readable_payloads}
        if len(timeout_s_values) != 1:
            raise ValueError(f"{folder_utc}: sibling phases disagree on timeout_s: {timeout_s_values!r}.")
        run_end_minus_timeout_s = (
            sum(p["ticks"][-1].timestamp_s - p["ticks"][0].timestamp_s for p in readable_payloads)
            - next(iter(timeout_s_values))
        )

        for _, readable_status, read_error, payload in reads:
            rows.append(
                _lock_characterisation_row(
                    folder_utc, readable_status, read_error, payload,
                    run_end_minus_timeout_s=run_end_minus_timeout_s,
                )
            )

    df = _rows_table([vars(r) for r in rows], [f.name for f in fields(LockCharacterisationRow)])
    out_path = diagnostics_dir / "lock_characterisation.csv"
    df.to_csv(out_path, index=False, lineterminator="\n")
    print(f"s01_extract (lock characterisation): wrote {len(df)}-row {out_path}.")


if __name__ == "__main__":
    import sys

    if "--time-limited-launches" in sys.argv[1:]:
        main_time_limited_launches()
    elif "--lock-characterisation" in sys.argv[1:]:
        main_lock_characterisation()
    else:
        main()
