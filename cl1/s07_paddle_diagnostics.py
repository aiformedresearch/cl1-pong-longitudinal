"""s07_paddle_diagnostics - descriptive diagnostics of motor control.

Reads manifest.parquet, game_events.parquet, ticks.parquet,
motor_regions.parquet, session_meta.json and design.yaml, and writes
diagnostics/motor_control.csv, one row per phase (columns in CODEBOOK.md).
Supplementary Fig. 2 draws this table, so s07 runs before s06. The table is
descriptive: it excludes nothing and changes no analysis set (design.yaml
`qc.descriptive_z.phase_flag.affects_analysis_set`).

It imports neither `cl` nor another stage, so the helpers it shares with
s03_qc (`same_position_runs`, the robust z and the Tukey fence) are written
again here.

Three series are kept apart:

* the ball-impact run, on `ball_y` of the HIT rows of game_events.parquet
* the paddle-impact run, on `paddle_centre_y` of the same rows. The median
  gap between impacts is about 16 s and the paddle can move in between, so
  this is not immobility.
* tick immobility, on `paddle_centre_y` of ticks.parquet. Ticks are
  simulation state with no measurement noise, so a tick is immobile when its
  position equals the previous one, with no tolerance.

`MBI_command` describes the decoded command and `paddle_realized_move_index`
the movement made. Neither reads `paddle_y_vel_px_per_frame` (design.yaml
`motor.forbidden_source`): the game does not update it on a zero command,
and it stays non-zero at an end stop, where the position is clamped.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

_PHASE_IDENTITY_COLUMNS = (
    "folder_utc",
    "measure_id",
    "phase",
    "phase_ordinal",
    "physical_execution_id",
)
"""The identity columns of a phase, as in s01_extract `_phase_table_identity`."""

_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
_DEFAULT_DIAGNOSTICS_DIR = _DEFAULT_OUTPUT_DIR / "diagnostics"

# Consistency constants of Iglewicz & Hoaglin (1993), as in design.yaml
# `qc.descriptive_z.constants` (main() checks that they agree).
_MAD_K = 0.6745         # Phi^-1(0.75): scales the MAD to sigma for normal data
_MEANAD_K = 1.2533141   # sqrt(pi/2): scales the mean-abs-dev to sigma (MAD==0 fallback)

_MIN_EPISODE_IMPACTS = 3  # n_episodes_k3 counts the episodes of at least 3 impacts


def same_position_runs(impacts: Sequence[float], tol: float) -> int:
    """The longest run of consecutive impacts within `tol` px of the run's
    first impact, not of the previous one. `impacts` are the positions of
    one signal at the HITs of a phase, in time order (s03: design.yaml
    `qc.ball_qc.position_field`; s07: `qc.descriptive_z.phase_flag.signals`),
    so a MISS does not break a run: the run is geometric, not a score. s03
    and s07 each have their own copy.
    """
    n = len(impacts)
    if n == 0:
        return 0
    best = 1
    for i in range(n):
        if n - i <= best:
            break  # no remaining start position can beat the current best
        anchor = impacts[i]
        j = i + 1
        while j < n and abs(impacts[j] - anchor) <= tol:
            j += 1
        best = max(best, j - i)
    return best


def same_position_episodes(
    times: Sequence[float], positions: Sequence[float], tol: float
) -> list[tuple[int, float, float]]:
    """Split the time-ordered impacts of one phase, from left to right, into
    non-overlapping episodes within `tol` of their first impact, and return
    `(length, t_first, t_last)` per episode.

    An episode starts where the previous one ends, so the longest episode
    can be shorter than the run of `same_position_runs`, which tries every
    impact as a start.
    """
    n = len(positions)
    episodes: list[tuple[int, float, float]] = []
    i = 0
    while i < n:
        anchor = positions[i]
        j = i + 1
        while j < n and abs(positions[j] - anchor) <= tol:
            j += 1
        episodes.append((j - i, times[i], times[j - 1]))
        i = j
    return episodes


def tick_immobility(
    times: Sequence[float], positions: Sequence[float], *, min_episode_ticks: int
) -> tuple[float, float]:
    """The longest immobile time (s) and the immobile fraction of one phase,
    from its ticks in time order. A run of equal positions counts only with
    at least `min_episode_ticks` ticks (design.yaml
    `qc.long_dwell.min_episode_ticks`) and lasts `t_last - t_first`. The
    fraction is the counted time over the tick span of the phase, NaN when
    the span is zero.
    """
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


def endstop_summary(paddle_y_raw: Sequence[int], *, low: int, high: int) -> tuple[float, str]:
    """The fraction of impacts with the paddle at an end of its travel,
    `low` or `high` (design.yaml `qc.paddle_plateau.endstop_positions_px`:
    0 and 225, the bounds of the raw range, not a chosen threshold), and
    the end occupied, `"0"` or `"225"`. It is `"both"` when the paddle was at
    both ends and `"none"` when it was at neither. With no impact the
    fraction is NaN.
    """
    arr = np.asarray(paddle_y_raw)
    n = len(arr)
    if n == 0:
        return float("nan"), "none"
    at_low = arr == low
    at_high = arr == high
    n_low, n_high = int(at_low.sum()), int(at_high.sum())
    fraction = float(n_low + n_high) / n
    if n_low == 0 and n_high == 0:
        which = "none"
    elif n_low > 0 and n_high > 0:
        which = "both"
    else:
        which = str(low) if n_low > n_high else str(high)
    return fraction, which


# The `game_state` values of ticks.parquet, as the game names its states. In
# a motor-active state the game may just have applied a decoded command to
# the paddle, so a Δy is that command, possibly zero. In RESET the game
# moves the paddle to the centre, and in PAUSED and POST_GAME it does not
# advance, so a change there is not a command.
_MOTOR_ACTIVE_GAME_STATES = frozenset(
    {"BALL_BELOW_PADDLE", "BALL_ABOVE_PADDLE", "BALL_HIT_PADDLE", "BALL_MISS"}
)
_NON_MOTOR_GAME_STATES = frozenset({"RESET", "PAUSED", "POST_GAME"})


def paddle_realized_move_index_for_phase(
    times: Sequence[float], paddle_y_raw: Sequence[float], game_states: Sequence[str]
) -> dict[str, Any]:
    """`paddle_realized_move_index` of one phase and its counts, from its
    ticks.

    The ticks are sorted by time, and each change `Δy = y[t] - y[t-1]` of
    `paddle_y_raw` is classed by the game state of tick t. In a motor-active
    state Δy > 0 is up (+y is up in the game, see `compute_motor_bias_index`),
    Δy < 0 is down and Δy = 0 is counted in `n_zero_realized`, out of the
    index. In a non-motor state the change is left out of all three counts,
    so the jump of a RESET tick is not read as a move. An unknown state
    raises AssertionError.

    The index is `(n_up - n_down) / (n_up + n_down)`, NaN with the reason
    `n_up_plus_n_down_eq_0` when the denominator is 0.
    """
    order = sorted(range(len(times)), key=lambda i: times[i])
    y = [paddle_y_raw[i] for i in order]
    state = [game_states[i] for i in order]

    n_up = n_down = n_zero = n_excluded_non_motor = 0
    for t in range(1, len(order)):
        s = state[t]
        if s in _MOTOR_ACTIVE_GAME_STATES:
            delta = y[t] - y[t - 1]
            if delta > 0:
                n_up += 1
            elif delta < 0:
                n_down += 1
            else:
                n_zero += 1
        elif s in _NON_MOTOR_GAME_STATES:
            n_excluded_non_motor += 1
        else:
            raise AssertionError(
                f"paddle_realized_move_index_for_phase: unrecognised game_state {s!r} "
                "-- neither a known motor-active state nor a known non-motor state "
                "(the states of the game engine). Check it against the game_state "
                "values of the recordings before classifying it, rather than "
                "guessing."
            )

    denom = n_up + n_down
    if denom > 0:
        index = (n_up - n_down) / denom
        na_reason = None
    else:
        index = float("nan")
        na_reason = "n_up_plus_n_down_eq_0"

    return {
        "paddle_realized_move_index": index,
        "paddle_realized_move_index_na_reason": na_reason,
        "n_up_realized": n_up,
        "n_down_realized": n_down,
        "n_zero_realized": n_zero,
        "n_excluded_non_motor_realized": n_excluded_non_motor,
        "n_deltas_realized": max(len(order) - 1, 0),
    }


def iglewicz_hoaglin_z(values: Sequence[float]) -> tuple[list[float], str]:
    """Modified z-score of Iglewicz & Hoaglin (1993) and its
    standardisation, "MAD" by default. It is "MeanAD" when the MAD is 0 and
    "degenerate" when all values are equal (z is then 0.0, not NaN). It sets
    no threshold.
    """
    n = len(values)
    if n == 0:
        return [], "degenerate"
    med = statistics.median(values)
    abs_dev = [abs(v - med) for v in values]
    mad = statistics.median(abs_dev)
    if mad > 0.0:
        return [_MAD_K * (v - med) / mad for v in values], "MAD"
    meanad = sum(abs_dev) / n
    if meanad > 0.0:
        return [(v - med) / (_MEANAD_K * meanad) for v in values], "MeanAD"
    return [0.0] * n, "degenerate"


def phase_flags(values: Sequence[float], *, z_thr: float, iqr_k: float) -> tuple[list[bool], str]:
    """Per-phase flag of one signal: |Iglewicz-Hoaglin z| > z_thr and a
    value above the upper Tukey fence, Q3 + iqr_k * IQR, over the values of
    all phases (design.yaml `qc.descriptive_z.phase_flag`). Returns the flags
    and the standardisation of z, as `iglewicz_hoaglin_z` returns it. Fewer
    than 3 values or a degenerate z flag nothing. A flag excludes nothing."""
    n = len(values)
    z, scale = iglewicz_hoaglin_z(values)
    if n < 3 or scale == "degenerate":
        return [False] * n, scale
    q1, q3 = np.percentile(np.asarray(values, dtype=float), [25.0, 75.0])
    fence = q3 + iqr_k * (q3 - q1)
    return [bool(abs(zi) > z_thr and v > fence) for v, zi in zip(values, z, strict=True)], scale


def _motor_regions_restricted_to_active_game_states(
    motor_regions: pd.DataFrame, ticks: pd.DataFrame
) -> pd.DataFrame:
    """Keep the `motor_regions` rows that fall in a motor-active game state.

    `motor_regions` has no `game_state`, so each row takes the state of the
    last tick at or before its `timestamp_s` in its phase (backward as-of
    join). The rows in RESET, PAUSED and POST_GAME are dropped, not counted
    as zero, because the game repeats the last command through a pause.
    """
    identity_cols = list(_PHASE_IDENTITY_COLUMNS)
    if motor_regions.empty:
        return motor_regions.assign(game_state=pd.Series(dtype=object))
    mr = motor_regions.sort_values("timestamp_s")
    tk = ticks[identity_cols + ["timestamp_s", "game_state"]].sort_values("timestamp_s")
    merged = pd.merge_asof(mr, tk, on="timestamp_s", by=identity_cols, direction="backward")
    return merged[merged["game_state"].isin(_MOTOR_ACTIVE_GAME_STATES)]


def compute_motor_bias_index(
    motor_regions: pd.DataFrame, *, expected_identities: Sequence[dict[str, Any]], zero_tol: float
) -> pd.DataFrame:
    """`MBI_command` and its counts for each phase of `expected_identities`,
    from the decoded command, not the movement made.

    The command of a tick is `-down_value` when `down_value > up_value` and
    `up_value` otherwise, the winner-takes-all rule of the cl-pong motor
    decoding. The command is added to the paddle's y, and +y is up in the
    game and in the recorded coordinates. So a command above `zero_tol` is
    up and one below `-zero_tol` is down (design.yaml
    `motor.sign_convention`).

    A tick with a missing value is null. `MBI_command = (n_up - n_down) /
    (n_up + n_down)`, NaN with the reason `n_up_plus_n_down_eq_0` when the
    denominator is 0. The caller keeps only the ticks in a motor-active game
    state (`_motor_regions_restricted_to_active_game_states`).
    """
    grouped = {
        key: group
        for key, group in motor_regions.groupby(list(_PHASE_IDENTITY_COLUMNS), sort=False, dropna=False)
    }
    empty = motor_regions.iloc[0:0]

    rows: list[dict[str, Any]] = []
    for identity in expected_identities:
        key = tuple(identity[col] for col in _PHASE_IDENTITY_COLUMNS)
        group = grouped.get(key, empty)
        down = pd.to_numeric(group["paddle_action_down_value"])
        up = pd.to_numeric(group["paddle_action_up_value"])
        both_present = down.notna() & up.notna()

        command = pd.Series(np.nan, index=group.index, dtype=float)
        down_wins = both_present & (down > up)
        up_wins_or_tie = both_present & ~(down > up)
        command.loc[down_wins] = -down.loc[down_wins]
        command.loc[up_wins_or_tie] = up.loc[up_wins_or_tie]

        is_up = command > zero_tol
        is_down = command < -zero_tol
        is_null = ~both_present | (~is_down & ~is_up)

        n_up = int(is_up.sum())
        n_down = int(is_down.sum())
        n_null = int(is_null.sum())
        n_ticks = int(len(group))
        denom = n_up + n_down
        if denom > 0:
            mbi = (n_up - n_down) / denom
            na_reason = None
        else:
            mbi = float("nan")
            na_reason = "n_up_plus_n_down_eq_0"

        rows.append(
            {
                **identity,
                "MBI_command": mbi,
                "MBI_command_na_reason": na_reason,
                "n_up": n_up,
                "n_down": n_down,
                "n_null": n_null,
                "n_ticks": n_ticks,
            }
        )
    return pd.DataFrame(rows)


def assemble_motor_control(
    game_events: pd.DataFrame,
    ticks: pd.DataFrame,
    motor_regions: pd.DataFrame,
    *,
    expected_identities: Sequence[dict[str, Any]],
    tol_px: float,
    flag_z_thr: float,
    flag_iqr_k: float,
    mbi_zero_tol: float,
    min_episode_ticks: int,
    endstop_positions_px: Sequence[int],
) -> pd.DataFrame:
    """The rows of motor_control.csv, one per phase of `expected_identities`,
    so that a phase with no HIT still has its row. The z of each series is
    computed on the session maxima over the three phases and copied to the
    phase rows of the session, and the flags on the phase values. No file
    I/O.
    """
    tick_groups = {
        key: group.sort_values("timestamp_s")
        for key, group in ticks.groupby(list(_PHASE_IDENTITY_COLUMNS), sort=False, dropna=False)
    }
    game_events_by_key = {
        key: group for key, group in game_events.groupby(list(_PHASE_IDENTITY_COLUMNS), sort=False, dropna=False)
    }
    empty_game_events = game_events.iloc[0:0]
    endstop_low, endstop_high = endstop_positions_px

    rows: list[dict] = []
    ball_by_session: dict[str, dict[str, int]] = {}
    paddle_by_session: dict[str, dict[str, int]] = {}
    dwell_by_session: dict[str, dict[str, float]] = {}

    for identity in expected_identities:
        key = tuple(identity[col] for col in _PHASE_IDENTITY_COLUMNS)
        group = game_events_by_key.get(key, empty_game_events)
        hits = group[group["kind"] == "HIT"].sort_values("timestamp_s")
        ball_positions = hits["ball_y"].tolist()
        paddle_positions = hits["paddle_centre_y"].tolist()
        times = hits["timestamp_s"].tolist()
        raw = hits["paddle_y_raw"].tolist()

        ball_impact_run = same_position_runs(ball_positions, tol_px)
        paddle_impact_run = same_position_runs(paddle_positions, tol_px)
        episodes = same_position_episodes(times, paddle_positions, tol_px)
        qualifying = [ep for ep in episodes if ep[0] >= _MIN_EPISODE_IMPACTS]
        n_episodes_k3 = len(qualifying)
        episodes_total_duration_s = float(sum(t1 - t0 for _, t0, t1 in qualifying))
        endstop_fraction, endstop_which = endstop_summary(raw, low=endstop_low, high=endstop_high)

        tick_group = tick_groups[key]
        immobile_max_run_s, immobile_fraction = tick_immobility(
            tick_group["timestamp_s"].tolist(),
            tick_group["paddle_centre_y"].tolist(),
            min_episode_ticks=min_episode_ticks,
        )
        realized = paddle_realized_move_index_for_phase(
            tick_group["timestamp_s"].tolist(),
            tick_group["paddle_y_raw"].tolist(),
            tick_group["game_state"].tolist(),
        )

        rows.append(
            {
                **identity,
                "ball_impact_run": ball_impact_run,
                "paddle_impact_run": paddle_impact_run,
                "n_episodes_k3": n_episodes_k3,
                "episodes_total_duration_s": episodes_total_duration_s,
                "endstop_fraction": endstop_fraction,
                "endstop_which": endstop_which,
                "immobile_max_run_s": immobile_max_run_s,
                "immobile_fraction": immobile_fraction,
                **realized,
            }
        )
        folder = identity["folder_utc"]
        ball_by_session.setdefault(folder, {})[identity["phase"]] = ball_impact_run
        paddle_by_session.setdefault(folder, {})[identity["phase"]] = paddle_impact_run
        dwell_by_session.setdefault(folder, {})[identity["phase"]] = immobile_max_run_s

    df = pd.DataFrame(rows)

    folders = sorted(ball_by_session)
    ball_session_values = [max(ball_by_session[f].values()) for f in folders]
    paddle_session_values = [max(paddle_by_session[f].values()) for f in folders]
    dwell_session_values = [max(dwell_by_session[f].values()) for f in folders]

    ball_z, ball_scale = iglewicz_hoaglin_z(ball_session_values)
    paddle_z, paddle_scale = iglewicz_hoaglin_z(paddle_session_values)
    dwell_z, dwell_scale = iglewicz_hoaglin_z(dwell_session_values)

    ball_z_by_folder = dict(zip(folders, ball_z))
    paddle_z_by_folder = dict(zip(folders, paddle_z))
    dwell_z_by_folder = dict(zip(folders, dwell_z))

    df["ball_impact_run_z"] = df["folder_utc"].map(ball_z_by_folder)
    df["ball_impact_run_z_scale"] = ball_scale
    df["paddle_impact_run_z"] = df["folder_utc"].map(paddle_z_by_folder)
    df["paddle_impact_run_z_scale"] = paddle_scale
    df["immobile_max_run_z"] = df["folder_utc"].map(dwell_z_by_folder)
    df["immobile_max_run_z_scale"] = dwell_scale

    for signal in ("ball_impact_run", "paddle_impact_run"):
        flags, scale = phase_flags(df[signal].tolist(), z_thr=flag_z_thr, iqr_k=flag_iqr_k)
        df[f"{signal}_flag"] = flags
        df[f"{signal}_flag_scale"] = scale

    active_motor_regions = _motor_regions_restricted_to_active_game_states(motor_regions, ticks)
    mbi = compute_motor_bias_index(active_motor_regions, expected_identities=expected_identities, zero_tol=mbi_zero_tol)
    df = df.merge(mbi, on=list(_PHASE_IDENTITY_COLUMNS), how="left")

    return df


def _load_motor_regions_min_diff(session_meta_path: Path) -> float:
    """`motor_decoding.motor_regions_min_diff` of session_meta.json, the zero
    tolerance of the command, checked to be 0.0 in every file. s01 already
    checks that it is the same in every file
    (`_extract_campaign_constants_for_identity`).
    """
    session_meta = json.loads(session_meta_path.read_text(encoding="utf-8"))
    values = {
        entry["campaign_constants"]["motor_decoding"]["motor_regions_min_diff"]
        for entry in session_meta.values()
    }
    if len(values) != 1:
        raise AssertionError(
            f"session_meta.json: motor_regions_min_diff is not constant across files: {sorted(values)} "
            "(the zero tolerance is not a free choice -- it must be verified across all the analysis files)."
        )
    (value,) = values
    if value != 0.0:
        raise AssertionError(
            f"session_meta.json: motor_regions_min_diff = {value!r}, expected 0.0."
        )
    return value


def _assert_manifest_matches_running_code(manifest: pd.DataFrame) -> None:
    """Stop if manifest.parquet was written by another code tree, so that a
    partial rerun cannot claim a provenance it does not have. The hash is
    computed as s01 writes it, the sha256 of s0[1-9]_*.py sorted by name with
    LF line endings, so the check also works outside a git checkout. Every
    stage has its own copy.
    """
    script_paths = sorted(Path(__file__).resolve().parent.glob("s0[1-9]_*.py"))
    digest = hashlib.sha256()
    for path in script_paths:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    running_hash = digest.hexdigest()

    manifest_hashes = set(manifest["analysis_code_hash"].unique())
    if manifest_hashes != {running_hash}:
        message = (
            "manifest produced by a different code tree: regenerate from s01 "
            f"(manifest.parquet analysis_code_hash={sorted(manifest_hashes)!r}, "
            f"running code tree hash={running_hash!r})."
        )
        raise RuntimeError(message)


def _assert_config_sha256_matches_running_design(manifest: pd.DataFrame) -> None:
    """Stop if manifest.parquet was written with a design.yaml other than the
    one on disk. The hash is the sha256 of the raw bytes, as s01 writes it.
    Every stage has its own copy.
    """
    running_config_sha256 = hashlib.sha256(_DEFAULT_DESIGN_YAML_PATH.read_bytes()).hexdigest()
    manifest_hashes = set(manifest["config_sha256"].unique())
    if manifest_hashes != {running_config_sha256}:
        raise RuntimeError(
            "manifest produced from a different design.yaml than the one on "
            f"disk right now: regenerate from s01 (manifest.parquet "
            f"config_sha256={sorted(manifest_hashes)!r}, running design.yaml "
            f"sha256={running_config_sha256!r})."
        )


def _assert_single_paddle_height(ticks: pd.DataFrame) -> None:
    """Stop unless every tick has the same paddle height,
    `2*(paddle_centre_y - paddle_y_raw)`. `paddle_realized_move_index` reads
    `paddle_y_raw`, the lower edge, so a change of height would count as a
    move. This check is how design.yaml excludes `height_change`."""
    heights = np.unique(2.0 * (ticks["paddle_centre_y"] - ticks["paddle_y_raw"]))
    if len(heights) != 1:
        raise RuntimeError(
            f"s07: the paddle height takes {len(heights)} values ({heights[:3].tolist()}...), "
            "and the realized move index has no rule for a change of height."
        )


def main() -> None:
    """Run as `python cl1/s07_paddle_diagnostics.py`, with no arguments,
    after s01_extract.py has written manifest.parquet, game_events.parquet,
    ticks.parquet, motor_regions.parquet and session_meta.json. Descriptive
    only: it gates nothing in any other stage.
    """
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    flag_cfg = design["qc"]["descriptive_z"]["phase_flag"]
    if (
        list(flag_cfg["signals"]) != ["ball_impact_run", "paddle_impact_run"]
        or flag_cfg["unit"] != "phase"
        or flag_cfg["propagation"] != "none"
        or flag_cfg["tukey_conjunction"]["side"] != "high"
        or flag_cfg["affects_analysis_set"] is not False
    ):
        raise RuntimeError(
            f"s07: design.qc.descriptive_z.phase_flag={flag_cfg!r} -- only per-phase flags of "
            "ball_impact_run and paddle_impact_run, upper Tukey fence, no propagation and no "
            "exclusion, are implemented."
        )
    if design["qc"]["descriptive_z"]["constants"] != {"mad": _MAD_K, "meanad": _MEANAD_K}:
        raise RuntimeError(
            f"s07: design.qc.descriptive_z.constants={design['qc']['descriptive_z']['constants']!r}, "
            f"but iglewicz_hoaglin_z uses mad={_MAD_K} and meanad={_MEANAD_K}."
        )
    if design["qc"]["long_dwell"]["zero_tolerance_px"] != 0:
        raise RuntimeError(
            f"s07: design.qc.long_dwell.zero_tolerance_px={design['qc']['long_dwell']['zero_tolerance_px']!r}, "
            "but tick_immobility counts a tick as immobile only when its position equals the previous one."
        )
    # The motor rules implemented here are checked against design.yaml, so
    # that a change of configuration stops the run.
    motor_cfg = design["motor"]
    if motor_cfg["command_rule"] != "winner_takes_all":
        raise RuntimeError(
            f"s07: design.motor.command_rule={motor_cfg['command_rule']!r}, "
            "but only winner_takes_all is implemented."
        )
    if motor_cfg["forbidden_source"] != "paddle_y_vel_px_per_frame":
        raise RuntimeError(
            "s07: design.motor.forbidden_source changed, but only the exclusion "
            "of paddle_y_vel_px_per_frame is implemented."
        )
    # reset_position, pause and non_motor_transition are excluded by game
    # state; height_change by requiring one paddle height in every tick.
    if list(motor_cfg["paddle_realized_move_index"]["exclude"]) != [
        "reset_position", "pause", "height_change", "non_motor_transition"
    ]:
        raise RuntimeError(
            "s07: design.motor.paddle_realized_move_index.exclude changed, but "
            "the non-motor tick classification implemented here covers exactly "
            "reset_position, pause, height_change and non_motor_transition."
        )

    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)
    game_events = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "game_events.parquet")
    ticks = pd.read_parquet(
        _DEFAULT_OUTPUT_DIR / "ticks.parquet",
        columns=[*_PHASE_IDENTITY_COLUMNS, "timestamp_s", "game_state", "paddle_centre_y", "paddle_y_raw"],
    )
    _assert_single_paddle_height(ticks)
    motor_regions = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "motor_regions.parquet")
    mbi_zero_tol = _load_motor_regions_min_diff(_DEFAULT_OUTPUT_DIR / "session_meta.json")

    # The phases of manifest.parquet drive the loop: one row per phase, always.
    expected_identities = manifest[list(_PHASE_IDENTITY_COLUMNS)].to_dict("records")

    print("Computing motor-control diagnostics (descriptive) ...", flush=True)
    motor_control = assemble_motor_control(
        game_events,
        ticks,
        motor_regions,
        expected_identities=expected_identities,
        tol_px=design["qc"]["ball_qc"]["tol_px"],
        flag_z_thr=float(flag_cfg["z_thr"]),
        flag_iqr_k=float(flag_cfg["tukey_conjunction"]["iqr_k"]),
        mbi_zero_tol=mbi_zero_tol,
        min_episode_ticks=design["qc"]["long_dwell"]["min_episode_ticks"],
        endstop_positions_px=design["qc"]["paddle_plateau"]["endstop_positions_px"],
    )

    _DEFAULT_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = _DEFAULT_DIAGNOSTICS_DIR / "motor_control.csv"
    for signal in ("ball_impact_run", "paddle_impact_run"):
        flagged = motor_control.loc[motor_control[f"{signal}_flag"], ["measure_id", "phase", signal]]
        print(f"s07: {signal}_flag set on {len(flagged)} phase(s): {flagged.values.tolist()}", flush=True)
    motor_control.to_csv(output_path, index=False, lineterminator="\n")
    print(f"s07_paddle_diagnostics: wrote {len(motor_control)} row(s) to {output_path}", flush=True)


if __name__ == "__main__":
    main()
