"""s02_behaviour - rally segmentation and behavioural metrics.

Reads manifest.parquet, game_events.parquet, ticks.parquet and design.yaml,
and writes rally_durations.csv and the behavioural rows of long.csv
(columns in CODEBOOK.md). It runs no statistical test. A rally that starts
`analysis_window_s` or more after the first tick of its phase is in no
window and is not written to rally_durations.csv (design.yaml
`windows.tail_policy`): it is counted and printed.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import yaml

_VALID_KINDS = frozenset({"HIT", "MISS"})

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


@dataclass(frozen=True)
class GameEvent:
    """One HIT or MISS of game_events.parquet, a gamestate transition.
    Defined here, not imported from s01_extract: stages do not import each
    other.
    """

    timestamp_s: float
    kind: str  # "HIT" or "MISS"


@dataclass(frozen=True)
class Rally:
    """One completed rally: HITs, possibly none, closed by one MISS.
    `n_hits` is its length L. `t_start_s` is the time of the first HIT, or
    of the MISS itself for an ace (`n_hits == 0`), and `t_end_s` the time of
    the closing MISS.
    """

    t_start_s: float
    t_end_s: float
    n_hits: int

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s


@dataclass(frozen=True)
class Window:
    """A named time window over a phase, half-open [t_start_s, t_end_s)."""

    name: str  # "full" | "T1" | "T2"
    t_start_s: float
    t_end_s: float


def segment_rallies(game_events: Sequence[GameEvent]) -> list[Rally]:
    """The completed rallies of one phase, from its HIT and MISS events in
    time order (transitions, not ticks: s01_extract `extract_game_events`).
    Each rally is a run of HITs, possibly none, closed by one MISS. HITs
    after the last MISS, a rally still under way, are dropped, but s01
    requires an analysis phase to end with a MISS
    (`_check_termination_coherence`). Raises ValueError on another kind or
    on events out of time order.
    """
    rallies: list[Rally] = []
    n_hits = 0
    t_first_hit: float | None = None
    prev_t: float | None = None
    for event in game_events:
        if event.kind not in _VALID_KINDS:
            raise ValueError(
                f"s02_behaviour.segment_rallies: unexpected game event kind "
                f"{event.kind!r} (expected 'HIT' or 'MISS')"
            )
        if prev_t is not None and event.timestamp_s < prev_t:
            raise ValueError(
                "s02_behaviour.segment_rallies requires game_events sorted by "
                "timestamp_s ascending (one phase's transition stream)"
            )
        prev_t = event.timestamp_s

        if event.kind == "HIT":
            if n_hits == 0:
                t_first_hit = event.timestamp_s
            n_hits += 1
        else:  # MISS
            t_start = t_first_hit if n_hits > 0 else event.timestamp_s
            rallies.append(Rally(t_start_s=t_start, t_end_s=event.timestamp_s, n_hits=n_hits))
            n_hits = 0
            t_first_hit = None
    return rallies


def windows(
    t0: float,
    t_last_tick: float,
    *,
    analysis_window_s: float,
    t1: tuple[float, float],
    t2: tuple[float, float],
) -> dict[str, Window]:
    """The full, T1 and T2 windows of a phase, half-open, at fixed offsets
    from `t0`, the first gamestate tick of the phase (not a game event):
    full is `[t0, t0 + analysis_window_s)`, T1 `[t0 + t1[0], t0 + t1[1])`
    and T2 `[t0 + t2[0], t0 + t2[1])` (design.yaml `windows`). The offsets
    do not depend on the end of the phase, so a longer tail does not shift
    T2. Raises ValueError unless `t_last_tick > t0`.
    """
    if t_last_tick <= t0:
        raise ValueError(
            f"s02_behaviour.windows requires t_last_tick > t0, got "
            f"t0={t0!r}, t_last_tick={t_last_tick!r}"
        )
    return {
        "full": Window("full", t0, t0 + analysis_window_s),
        "T1": Window("T1", t0 + t1[0], t0 + t1[1]),
        "T2": Window("T2", t0 + t2[0], t0 + t2[1]),
    }


def _rallies_in_window(rallies: Sequence[Rally], window: Window) -> list[Rally]:
    """The rallies of a window, by opening (design.yaml
    `windows.rally_policy`): a rally belongs, whole, to the window that
    contains its `t_start_s`, even when it ends after the window.
    """
    return [r for r in rallies if window.t_start_s <= r.t_start_s < window.t_end_s]


def metric_hit_miss(rallies: Sequence[Rally]) -> float:
    """hit_miss = N_hit / N_miss over the window. Each rally ends with one
    MISS, so this is also the mean rally length. NA when the window has no
    rally.
    """
    n_miss = len(rallies)
    if n_miss == 0:
        return math.nan
    n_hit = sum(r.n_hits for r in rallies)
    return n_hit / n_miss


def metric_longest_rally(rallies: Sequence[Rally]) -> float:
    """The largest length among the completed rallies of the window; a rally
    still under way is not in `rallies`. NA when the window has no rally.
    """
    if not rallies:
        return math.nan
    return float(max(r.n_hits for r in rallies))


def metric_ace_ratio(rallies: Sequence[Rally], *, ace_max_hits: int) -> float:
    """ace_ratio = #{L <= ace_max_hits} / N_miss (design.yaml
    `behaviour.ace_max_hits`), NA when the window has no rally. Its polarity,
    applied by s05, is -1: fewer aces is the better outcome.
    """
    n_miss = len(rallies)
    if n_miss == 0:
        return math.nan
    n_ace = sum(1 for r in rallies if r.n_hits <= ace_max_hits)
    return n_ace / n_miss


def assemble_behaviour_tables(
    game_events: pd.DataFrame,
    ticks: pd.DataFrame,
    *,
    expected_identities: Sequence[dict[str, Any]],
    analysis_window_s: float,
    t1_bounds: tuple[float, float],
    t2_bounds: tuple[float, float],
    ace_max_hits: int,
    on_phase_processed: Callable[[dict], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of rally_durations.csv and the behavioural rows of long.csv,
    with no file I/O. The loop runs over `expected_identities`, the phases
    of the manifest, so a phase with no HIT or MISS still gets its long.csv
    rows, with `n_rally` 0 and the metrics NA. The values are raw: s05
    applies the polarity (`apply_polarity`).

    A rally that starts `analysis_window_s` or more after the first tick is
    in no window and is not written: it is counted and printed. A phase
    with no tick raises ValueError. `on_phase_processed`, if given, is
    called after each phase, for the progress line.
    """
    tick_bounds = ticks.groupby(list(_PHASE_IDENTITY_COLUMNS), sort=False, dropna=False)[
        "timestamp_s"
    ].agg(["min", "max"])

    metric_fns: dict[str, Any] = {
        "hit_miss": metric_hit_miss,
        "longest_rally": metric_longest_rally,
        "ace_ratio": partial(metric_ace_ratio, ace_max_hits=ace_max_hits),
    }

    game_events_by_key = {
        key: group for key, group in game_events.groupby(list(_PHASE_IDENTITY_COLUMNS), sort=False, dropna=False)
    }
    empty_game_events = game_events.iloc[0:0]

    rally_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    tail_excluded_by_phase: dict[str, int] = {}
    for identity in expected_identities:
        key = tuple(identity[col] for col in _PHASE_IDENTITY_COLUMNS)
        group = game_events_by_key.get(key, empty_game_events)
        ordered = group.sort_values("timestamp_s")
        events = [
            GameEvent(timestamp_s=t, kind=k)
            for t, k in zip(ordered["timestamp_s"], ordered["kind"])
        ]
        rallies = segment_rallies(events)

        if key not in tick_bounds.index:
            raise ValueError(
                f"s02_behaviour.assemble_behaviour_tables: no gamestate ticks "
                f"found for phase {identity!r} (windows() needs the phase's "
                "first and last tick)"
            )
        t0, t_last_tick = tick_bounds.loc[key, "min"], tick_bounds.loc[key, "max"]
        phase_windows = windows(
            t0, t_last_tick,
            analysis_window_s=analysis_window_s, t1=t1_bounds, t2=t2_bounds,
        )

        for rally in rallies:
            t_start_rel_s = rally.t_start_s - t0
            if t_start_rel_s >= analysis_window_s:
                # windows.tail_policy: the tail only completes open rallies,
                # so a rally that starts there is counted, not written.
                tail_excluded_by_phase[identity["phase"]] = tail_excluded_by_phase.get(identity["phase"], 0) + 1
                continue
            assert 0.0 <= t_start_rel_s < analysis_window_s, (
                "s02_behaviour.assemble_behaviour_tables: t_start_rel_s="
                f"{t_start_rel_s} outside [0, {analysis_window_s}) for phase "
                f"{identity!r} after the tail filter: a segmentation error."
            )
            rally_rows.append(
                {
                    **identity,
                    "length": rally.n_hits,
                    "duration_s": rally.duration_s,
                    "t_start_rel_s": t_start_rel_s,
                }
            )

        for window_name, window in phase_windows.items():
            window_rallies = _rallies_in_window(rallies, window)
            n_rally = len(window_rallies)
            # Every NA value carries a reason (design.yaml
            # behaviour.na_rule_window: n_rally_0 -> all three NA).
            na_reason = "n_rally_0" if n_rally == 0 else None
            for metric_name, metric_fn in metric_fns.items():
                long_rows.append(
                    {
                        **identity,
                        "window": window_name,
                        "metric": metric_name,
                        "value": metric_fn(window_rallies),
                        "n_rally": n_rally,
                        "na_reason": na_reason,
                        # Not phase_duration_s: the tail adds no time support.
                        "T_valid_s": analysis_window_s,
                    }
                )

        if on_phase_processed is not None:
            on_phase_processed(identity)

    if tail_excluded_by_phase:
        n_excluded = sum(tail_excluded_by_phase.values())
        print(
            f"s02_behaviour.assemble_behaviour_tables: excluded {n_excluded} "
            "tail-open rally row(s) (t_start_rel_s >= analysis_window_s="
            f"{analysis_window_s}, windows.tail_policy: "
            f"complete_open_rallies_only) by phase: {dict(sorted(tail_excluded_by_phase.items()))}",
            flush=True,
        )

    return pd.DataFrame(rally_rows), pd.DataFrame(long_rows)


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


def main() -> None:
    """Run as `python cl1/s02_behaviour.py`, with no arguments, after
    s01_extract.py has written manifest.parquet, game_events.parquet and
    ticks.parquet to `_DEFAULT_OUTPUT_DIR`. Writes rally_durations.csv and
    long.csv to the same directory.
    """
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)
    game_events = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "game_events.parquet")
    ticks = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "ticks.parquet", columns=[*_PHASE_IDENTITY_COLUMNS, "timestamp_s"])

    # The phases of manifest.parquet drive the loop, not the groups found in
    # game_events.parquet.
    expected_identities = manifest[list(_PHASE_IDENTITY_COLUMNS)].to_dict("records")

    # Progress line on stdout, overwritten in place.
    total_to_process = len(expected_identities)
    processed = 0

    def _report_progress(identity: dict) -> None:
        nonlocal processed
        processed += 1
        label = f"{identity['folder_utc']}/{identity['phase']}"
        print(f"\r[{processed:>3}/{total_to_process}] {label}", end="", flush=True)

    windows_cfg = design["windows"]
    rally_durations, long_df = assemble_behaviour_tables(
        game_events,
        ticks,
        expected_identities=expected_identities,
        analysis_window_s=windows_cfg["analysis_window_s"],
        t1_bounds=tuple(windows_cfg["t1"]),
        t2_bounds=tuple(windows_cfg["t2"]),
        ace_max_hits=design["behaviour"]["ace_max_hits"],
        on_phase_processed=_report_progress,
    )
    print()  # move past the overwritten progress line

    _DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rally_durations.to_csv(_DEFAULT_OUTPUT_DIR / "rally_durations.csv", index=False, lineterminator="\n")
    long_df.to_csv(_DEFAULT_OUTPUT_DIR / "long.csv", index=False, lineterminator="\n")

    print(
        f"Wrote {len(rally_durations)} rally_durations.csv row(s) and "
        f"{len(long_df)} long.csv row(s) to {_DEFAULT_OUTPUT_DIR}."
    )


if __name__ == "__main__":
    main()
