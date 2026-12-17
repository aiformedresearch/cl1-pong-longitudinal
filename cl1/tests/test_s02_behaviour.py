"""Unit tests of s02_behaviour: rally segmentation, the three metrics, the
fixed windows, the by-opening rule, the tail rule and the NA rule.
"""

from __future__ import annotations

import math

import pandas as pd

from cl1.s02_behaviour import (
    GameEvent,
    Rally,
    assemble_behaviour_tables,
    metric_ace_ratio,
    metric_hit_miss,
    metric_longest_rally,
    segment_rallies,
    windows,
)
from cl1.s02_behaviour import _rallies_in_window

_POLARITY = {"hit_miss": 1, "longest_rally": 1, "ace_ratio": -1}
_ACE_MAX_HITS = 0


def _events(spec: list[tuple[float, str]]) -> list[GameEvent]:
    return [GameEvent(timestamp_s=t, kind=kind) for t, kind in spec]


def test_three_metric_errors_are_avoided() -> None:
    """Three errors a rally metric can make, as negative cases on one small
    synthetic sequence:

    1. ace_ratio polarity is -1 (fewer aces is better); +1 would score more
       aces as an improvement.
    2. hit_miss must be N_hit / N_miss (a ratio of totals), never the
       mean of the per-rally length array.
    3. longest_rally must be the max over completed rallies only:
       a running maximum could include the tail of
       a rally not yet terminated by a MISS.
    """
    # Rallies: an ace (0 hits), a 2-hit rally, a 5-hit rally, then two
    # trailing HITs with no closing MISS (an open, uncompleted rally).
    events = _events(
        [
            (0.0, "MISS"),  # ace: L = 0
            (1.0, "HIT"),
            (2.0, "HIT"),
            (3.0, "MISS"),  # L = 2
            (4.0, "HIT"),
            (5.0, "HIT"),
            (6.0, "HIT"),
            (7.0, "HIT"),
            (8.0, "HIT"),
            (9.0, "MISS"),  # L = 5
            (10.0, "HIT"),
            (11.0, "HIT"),  # open rally: never terminated, must be dropped
        ]
    )
    rallies = segment_rallies(events)

    assert [r.n_hits for r in rallies] == [0, 2, 5]

    # 1. ace_ratio polarity. `apply_polarity` lives only in s05, so the
    # sign this test guards is applied inline here.
    ace_ratio = metric_ace_ratio(rallies, ace_max_hits=_ACE_MAX_HITS)
    assert ace_ratio == 1 / 3
    assert ace_ratio * _POLARITY["ace_ratio"] == -1 / 3
    inverted_polarity = 1 / 3
    assert ace_ratio * _POLARITY["ace_ratio"] != inverted_polarity

    # 2. hit_miss as ratio of totals, not mean(per-rally length array).
    # On the rallies of segment_rallies N_rally == N_miss, so mean(L_i)
    # and N_hit/N_miss coincide numerically. They differ only when the
    # rally array also holds the unterminated trailing rally (check 3).
    # That is the case exercised here.
    hit_miss = metric_hit_miss(rallies)
    assert hit_miss == (0 + 2 + 5) / 3
    array_including_open_tail = [r.n_hits for r in rallies] + [2]  # the dangling 2-HIT tail
    mean_of_corrupted_array = sum(array_including_open_tail) / len(array_including_open_tail)
    assert hit_miss != mean_of_corrupted_array

    # 3. longest_rally over completed rallies only: the dangling 2-HIT
    # open tail must not surface as a 4th rally.
    assert metric_longest_rally(rallies) == 5.0
    assert len(rallies) == 3  # the open tail never became a 4th rally


def test_arl_equals_hit_miss_identity() -> None:
    """On synthetic data, verify the identity Average Rally Length
    (Sum(L_i) / N_rally) == N_hit / N_miss == hit_miss. Holds because
    every completed rally terminates in exactly one miss, so
    N_rally == N_miss.
    """
    events = _events(
        [
            (0.0, "HIT"),
            (1.0, "MISS"),  # L = 1
            (2.0, "MISS"),  # L = 0 (ace)
            (3.0, "HIT"),
            (4.0, "HIT"),
            (5.0, "HIT"),
            (6.0, "MISS"),  # L = 3
            (7.0, "HIT"),
            (8.0, "MISS"),  # L = 1
        ]
    )
    rallies = segment_rallies(events)
    n_rally = len(rallies)
    n_miss = n_rally  # every completed rally ends in exactly one miss
    n_hit = sum(r.n_hits for r in rallies)

    arl = sum(r.n_hits for r in rallies) / n_rally
    assert arl == n_hit / n_miss
    assert arl == metric_hit_miss(rallies)


_ANALYSIS_WINDOW_S = 2700.0
_T1_BOUNDS = (0.0, 600.0)
_T2_BOUNDS = (2100.0, 2700.0)


def test_windows_are_fixed_positions_not_phase_relative() -> None:
    """T1/T2 sit at fixed offsets from t0, regardless of how long the phase
    runs past `analysis_window_s` (i.e. regardless of its tail): two
    phases with different tails must produce the identical T2 window.
    """
    win_no_tail = windows(0.0, 2700.0, analysis_window_s=_ANALYSIS_WINDOW_S, t1=_T1_BOUNDS, t2=_T2_BOUNDS)
    win_with_tail = windows(0.0, 3100.0, analysis_window_s=_ANALYSIS_WINDOW_S, t1=_T1_BOUNDS, t2=_T2_BOUNDS)

    assert win_no_tail["T1"].t_start_s == 0.0 and win_no_tail["T1"].t_end_s == 600.0
    assert win_no_tail["T2"].t_start_s == 2100.0 and win_no_tail["T2"].t_end_s == 2700.0
    assert win_no_tail["full"].t_start_s == 0.0 and win_no_tail["full"].t_end_s == 2700.0

    # Identical T1/T2/full regardless of the phase's own (longer) tail:
    # anchoring T2 to the end of the phase would shift it.
    assert win_with_tail["T1"] == win_no_tail["T1"]
    assert win_with_tail["T2"] == win_no_tail["T2"]
    assert win_with_tail["full"] == win_no_tail["full"]


def test_by_opening_window_assignment() -> None:
    """Construct a rally that starts before a T1/T2 window boundary and
    ends after it. Assert the by_opening policy assigns the entire
    rally to the window in which it started, never splitting it across
    the boundary. Windows are at their fixed positions.
    """
    t0, t_last_tick = 0.0, 3000.0
    win = windows(t0, t_last_tick, analysis_window_s=_ANALYSIS_WINDOW_S, t1=_T1_BOUNDS, t2=_T2_BOUNDS)
    assert win["T1"].t_start_s == 0.0 and win["T1"].t_end_s == 600.0
    assert win["T2"].t_start_s == 2100.0 and win["T2"].t_end_s == 2700.0

    # A rally that opens at t=590 (inside T1) and closes at t=650
    # (already inside the T1/T2 gap, past the T1 boundary).
    straddling = Rally(t_start_s=590.0, t_end_s=650.0, n_hits=3)
    other_t1 = Rally(t_start_s=10.0, t_end_s=20.0, n_hits=1)
    other_t2 = Rally(t_start_s=2200.0, t_end_s=2210.0, n_hits=1)
    rallies = [other_t1, straddling, other_t2]

    in_t1 = _rallies_in_window(rallies, win["T1"])
    in_t2 = _rallies_in_window(rallies, win["T2"])

    assert straddling in in_t1
    assert straddling not in in_t2
    assert in_t1 == [other_t1, straddling]
    assert in_t2 == [other_t2]


def test_tail_closes_open_rally_with_full_length_but_does_not_admit_new_ones() -> None:
    """A rally opened at 2690 s and closed at 2750 s belongs to T2 with
    its full length, and one opened at 2710 s enters no window at all.
    The tail only completes a rally opened before `analysis_window_s`,
    with its full length. It never admits a rally that opens after the
    window closes.
    """
    win = windows(0.0, 3000.0, analysis_window_s=_ANALYSIS_WINDOW_S, t1=_T1_BOUNDS, t2=_T2_BOUNDS)

    opened_before_closed_in_tail = Rally(t_start_s=2690.0, t_end_s=2750.0, n_hits=7)
    opened_after_window = Rally(t_start_s=2710.0, t_end_s=2720.0, n_hits=1)
    rallies = [opened_before_closed_in_tail, opened_after_window]

    in_full = _rallies_in_window(rallies, win["full"])
    in_t2 = _rallies_in_window(rallies, win["T2"])

    assert in_full == [opened_before_closed_in_tail]
    assert in_t2 == [opened_before_closed_in_tail]
    assert in_t2[0].n_hits == 7  # full length, not truncated at 2700 s


def test_window_na_rule_n_rally_zero() -> None:
    """Construct a window with n_rally == 0 (e.g. one very long rally open
    across the boundary, by_opening policy). Assert hit_miss,
    longest_rally and ace_ratio are all reported as NA, never 0,
    because ratios over N_miss == 0 are undefined and max(empty set)
    does not exist; n_rally == 0 itself is still reported.
    """
    t0, t_last_tick = 0.0, 3000.0
    win = windows(t0, t_last_tick, analysis_window_s=_ANALYSIS_WINDOW_S, t1=_T1_BOUNDS, t2=_T2_BOUNDS)

    # A single rally opens well before the T1/T2 boundary and closes
    # well after it: by_opening keeps it whole in T1, leaving T2 empty.
    long_rally = Rally(t_start_s=100.0, t_end_s=2200.0, n_hits=50)
    rallies_in_t2 = _rallies_in_window([long_rally], win["T2"])

    assert rallies_in_t2 == []
    n_rally = len(rallies_in_t2)  # reported as 0, distinct from the NA metrics below
    assert n_rally == 0

    assert math.isnan(metric_hit_miss(rallies_in_t2))
    assert math.isnan(metric_longest_rally(rallies_in_t2))
    assert math.isnan(metric_ace_ratio(rallies_in_t2, ace_max_hits=_ACE_MAX_HITS))

    # NA must never silently become 0 through polarity application either.
    assert math.isnan(metric_ace_ratio(rallies_in_t2, ace_max_hits=_ACE_MAX_HITS) * _POLARITY["ace_ratio"])


def test_assemble_behaviour_tables_from_corpus_frames() -> None:
    """The assembly that turns game_events.parquet and ticks.parquet into
    rally_durations.csv and the behavioural rows of long.csv.

    Two-hit phase over the fixed windows (T1=[0,600), T2=[2100,2700)):
    one rally opens inside T1, one opens inside T2, so `full` sees both
    while T1 and T2 each see exactly one. This exercises the grouping, the
    by_opening window filter and the tick-derived t0 together, not each
    in isolation. The phase also has a short tail past 2700 s, which
    must not shift T2.
    """
    identity = {
        "folder_utc": "2026-03-28T00-00-00",
        "measure_id": "m1",
        "phase": "G1",
        "phase_ordinal": 0,
        "physical_execution_id": "exec1",
    }
    game_events_df = pd.DataFrame(
        [
            {**identity, "timestamp_s": 1.0, "kind": "HIT"},
            {**identity, "timestamp_s": 2.0, "kind": "MISS"},  # L=1, opens in T1
            {**identity, "timestamp_s": 2200.0, "kind": "HIT"},
            {**identity, "timestamp_s": 2202.0, "kind": "MISS"},  # L=1, opens in T2
        ]
    )
    ticks_df = pd.DataFrame(
        [
            {**identity, "timestamp_s": 0.0},
            {**identity, "timestamp_s": 2900.0},  # 200 s tail past analysis_window_s
        ]
    )

    rally_durations, long_df = assemble_behaviour_tables(
        game_events_df,
        ticks_df,
        expected_identities=[identity],
        analysis_window_s=_ANALYSIS_WINDOW_S,
        t1_bounds=_T1_BOUNDS,
        t2_bounds=_T2_BOUNDS,
        ace_max_hits=_ACE_MAX_HITS,
    )

    assert len(rally_durations) == 2
    assert sorted(rally_durations["length"]) == [1, 1]
    assert set(rally_durations["folder_utc"]) == {identity["folder_utc"]}
    assert "t_start_rel_s" in rally_durations.columns
    assert "t_start_s" not in rally_durations.columns
    assert rally_durations["t_start_rel_s"].between(0.0, _ANALYSIS_WINDOW_S, inclusive="left").all()

    value_by_window_metric = long_df.set_index(["window", "metric"])["value"]
    assert value_by_window_metric[("T1", "hit_miss")] == 1.0
    assert value_by_window_metric[("T2", "hit_miss")] == 1.0
    assert value_by_window_metric[("full", "hit_miss")] == 1.0

    n_rally_by_window = long_df.drop_duplicates("window").set_index("window")["n_rally"]
    assert n_rally_by_window["T1"] == 1
    assert n_rally_by_window["T2"] == 1
    assert n_rally_by_window["full"] == 2

    assert (long_df["T_valid_s"] == _ANALYSIS_WINDOW_S).all()


def test_assemble_behaviour_tables_excludes_tail_open_rallies(capsys) -> None:
    """windows.tail_policy: complete_open_rallies_only. A rally whose
    t_start_rel_s lands at/after analysis_window_s never opened within the
    study window and must not be emitted in rally_durations.csv, only
    counted and printed to stdout."""
    identity = {
        "folder_utc": "2026-03-28T00-00-00", "measure_id": "m1", "phase": "G1",
        "phase_ordinal": 0, "physical_execution_id": "exec1",
    }
    game_events_df = pd.DataFrame(
        [
            {**identity, "timestamp_s": 1.0, "kind": "HIT"},
            {**identity, "timestamp_s": 2.0, "kind": "MISS"},  # opens at t_rel=1.0, kept
            {**identity, "timestamp_s": 2710.0, "kind": "HIT"},
            {**identity, "timestamp_s": 2712.0, "kind": "MISS"},  # opens at t_rel=2710.0 (tail), excluded
        ]
    )
    ticks_df = pd.DataFrame(
        [
            {**identity, "timestamp_s": 0.0},
            {**identity, "timestamp_s": 2900.0},
        ]
    )

    rally_durations, _ = assemble_behaviour_tables(
        game_events_df,
        ticks_df,
        expected_identities=[identity],
        analysis_window_s=_ANALYSIS_WINDOW_S,
        t1_bounds=_T1_BOUNDS,
        t2_bounds=_T2_BOUNDS,
        ace_max_hits=_ACE_MAX_HITS,
    )

    assert len(rally_durations) == 1
    assert rally_durations.iloc[0]["t_start_rel_s"] == 1.0

    captured = capsys.readouterr()
    assert "excluded 1 tail-open rally" in captured.out
    assert "'G1': 1" in captured.out


def test_assemble_behaviour_tables_phase_with_zero_events_still_emits_row() -> None:
    """A phase expected by the
    manifest (`expected_identities`) but with zero HIT/MISS transitions in
    `game_events.parquet` must still produce its `long.csv` row (NA
    metrics, `n_rally=0`); a loop over `game_events.groupby(...)` would
    drop it. Two phases: one with events, one empty, both expected."""
    identity_with_events = {
        "folder_utc": "2026-03-28T00-00-00", "measure_id": "m1", "phase": "G1",
        "phase_ordinal": 0, "physical_execution_id": "exec1",
    }
    identity_empty = {
        "folder_utc": "2026-03-28T00-00-00", "measure_id": "m1", "phase": "REST",
        "phase_ordinal": 1, "physical_execution_id": "exec1",
    }
    game_events_df = pd.DataFrame(
        [
            {**identity_with_events, "timestamp_s": 1.0, "kind": "HIT"},
            {**identity_with_events, "timestamp_s": 2.0, "kind": "MISS"},
        ]
    )
    ticks_df = pd.DataFrame(
        [
            {**identity_with_events, "timestamp_s": 0.0},
            {**identity_with_events, "timestamp_s": 10.0},
            {**identity_empty, "timestamp_s": 0.0},
            {**identity_empty, "timestamp_s": 10.0},
        ]
    )

    rally_durations, long_df = assemble_behaviour_tables(
        game_events_df,
        ticks_df,
        expected_identities=[identity_with_events, identity_empty],
        analysis_window_s=_ANALYSIS_WINDOW_S,
        t1_bounds=_T1_BOUNDS,
        t2_bounds=_T2_BOUNDS,
        ace_max_hits=_ACE_MAX_HITS,
    )

    phases_in_long = set(long_df["phase"])
    assert phases_in_long == {"G1", "REST"}

    rest_full = long_df[(long_df["phase"] == "REST") & (long_df["window"] == "full")]
    assert len(rest_full) == 3  # the three metrics, each NA
    assert (rest_full["n_rally"] == 0).all()
    assert rest_full["value"].isna().all()
    # na_reason is filled wherever the value is NA.
    assert (rest_full["na_reason"] == "n_rally_0").all()
    g1_full = long_df[(long_df["phase"] == "G1") & (long_df["window"] == "full")]
    assert g1_full["na_reason"].isna().all()  # a real value: no reason needed


def test_an_ace_starts_at_its_own_miss() -> None:
    """An ace has no HIT: it starts and ends at its MISS (duration 0), never
    at the previous MISS, so that it falls in the window of its own time."""
    rallies = segment_rallies(_events([(10.0, "MISS"), (20.0, "HIT"), (30.0, "MISS"), (40.0, "MISS")]))
    assert [(r.t_start_s, r.t_end_s, r.n_hits) for r in rallies] == [(10.0, 10.0, 0), (20.0, 30.0, 1), (40.0, 40.0, 0)]
