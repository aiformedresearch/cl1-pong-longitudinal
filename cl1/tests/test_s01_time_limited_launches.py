"""Unit tests of the launches stopped by the run-time limit, `python
cl1/s01_extract.py --time-limited-launches`. It lives inside
s01_extract.py rather than in a stage of its own because it reads .h5
files and only s01_extract may import `cl`.

This feature never touches manifest.parquet, long.csv or the 26-session
analysis set. It writes only `diagnostics/time_limited_launches.csv` and
`diagnostics/time_limited_launches_long.csv`.
"""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cl1.s01_extract as s01_extract
from cl1.s01_extract import (
    GameEvent,
    GamestateTick,
    RawEventTable,
    TimeLimitedPhaseRow,
    _time_limited_folders,
    _endstop_summary_time_limited,
    _metric_ace_ratio_time_limited,
    _metric_hit_miss_time_limited,
    _metric_longest_rally_time_limited,
    _open_rally_at_end,
    _read_one_time_limited_phase,
    _same_position_runs_time_limited,
    _segment_rallies_time_limited,
    _tick_immobility_time_limited,
    _time_limited_long_rows,
    _time_limited_phase_row,
    _windows_time_limited,
    main_time_limited_launches,
)

_EXPECTED_CHANNELS = {
    "measuring_ids": sorted(set(range(64)) - {0, 4, 7, 56, 63}),
    "reference_channels": [4],
    "ground_channels": [0, 7, 56, 63],
}


# Pure algorithm helpers (each mirrors an existing s03/s07/s02 function)


def test_same_position_runs_time_limited_best_window_from_any_anchor() -> None:
    # Mirrors cl1.s03_qc.same_position_runs's own contract: the run can
    # start anywhere, not just a left-to-right greedy partition.
    assert _same_position_runs_time_limited([], 2.0) == 0
    assert _same_position_runs_time_limited([5.0], 2.0) == 1
    assert _same_position_runs_time_limited([1.0, 1.5, 5.0, 5.5, 6.0], 1.0) == 3
    # Boundary is inclusive (<= tol).
    assert _same_position_runs_time_limited([0.0, 2.0], 2.0) == 2
    assert _same_position_runs_time_limited([0.0, 2.01], 2.0) == 1


def test_tick_immobility_time_limited_exact_equality_no_tolerance() -> None:
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    positions = [10.0, 10.0, 10.0, 20.0, 30.0]
    max_run_s, fraction = _tick_immobility_time_limited(times, positions, min_episode_ticks=3)
    assert max_run_s == pytest.approx(2.0)  # ticks 0..2 tied at 10.0
    assert fraction == pytest.approx(2.0 / 4.0)  # dwell total / phase span

    # A lone unrepeated tick contributes 0 s of dwell.
    max_run_s2, fraction2 = _tick_immobility_time_limited([0.0, 1.0], [1.0, 2.0], min_episode_ticks=3)
    assert max_run_s2 == 0.0
    assert fraction2 == 0.0

    # Fewer than 2 ticks -> NaN fraction, per s07's own contract.
    _, fraction3 = _tick_immobility_time_limited([0.0], [1.0], min_episode_ticks=3)
    assert math.isnan(fraction3)
    _, fraction4 = _tick_immobility_time_limited([], [], min_episode_ticks=3)
    assert math.isnan(fraction4)


def test_tick_immobility_time_limited_ignores_runs_shorter_than_three_ticks() -> None:
    # Two-tick stills (0-1 and 3-4) are below the three-tick minimum; only
    # the run 5-8 counts.
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    positions = [1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0]
    assert _tick_immobility_time_limited(times, positions, min_episode_ticks=3) == (3.0, 3.0 / 8.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tick_immobility_time_limited_equals_s07_on_the_same_stretch(seed: int) -> None:
    """The helper of the time-limited launches and s07.tick_immobility give
    the same result on the same ticks, with the design.yaml minimum."""
    import yaml

    from cl1.s07_paddle_diagnostics import tick_immobility

    design = yaml.safe_load((Path(__file__).parents[1] / "design.yaml").read_text(encoding="utf-8"))
    k = int(design["qc"]["long_dwell"]["min_episode_ticks"])
    rng = np.random.default_rng(seed)
    times = np.round(np.cumsum(rng.choice([0.01, 0.02], size=3000)), 2).tolist()
    positions = np.repeat(rng.integers(0, 5, size=1000), rng.integers(1, 6, size=1000))[:3000].astype(float).tolist()
    assert _tick_immobility_time_limited(times, positions, min_episode_ticks=k) == tick_immobility(
        times, positions, min_episode_ticks=k
    )


def test_endstop_summary_time_limited() -> None:
    fraction, which = _endstop_summary_time_limited([0.0, 0.0, 100.0], low=0.0, high=225.0)
    assert fraction == pytest.approx(2.0 / 3.0)
    assert which == "0"

    fraction_b, which_b = _endstop_summary_time_limited([225.0, 100.0], low=0.0, high=225.0)
    assert fraction_b == pytest.approx(0.5)
    assert which_b == "225"

    fraction_c, which_c = _endstop_summary_time_limited([0.0, 225.0], low=0.0, high=225.0)
    assert fraction_c == 1.0
    assert which_c == "both"

    fraction_d, which_d = _endstop_summary_time_limited([100.0], low=0.0, high=225.0)
    assert fraction_d == 0.0
    assert which_d == "none"

    fraction_e, which_e = _endstop_summary_time_limited([], low=0.0, high=225.0)
    assert math.isnan(fraction_e)
    assert which_e == "none"


def _event(t: float, kind: str, ball_y: float = 1.0, paddle_y_raw: float = 2.0) -> GameEvent:
    return GameEvent(
        timestamp_s=t, kind=kind, ball_y=ball_y, paddle_y_raw=paddle_y_raw,
        paddle_centre_y=paddle_y_raw + 1.0, expected_hit_pos_y_px=1.0,
    )


def test_open_rally_at_end_trailing_hits_not_dropped() -> None:
    # Ends on a MISS -> no open rally.
    events_closed = [_event(0.0, "HIT"), _event(1.0, "MISS")]
    assert _open_rally_at_end(events_closed) == (None, 0)

    # Trailing HITs with no closing MISS -> the exact case
    # s02_behaviour.segment_rallies drops; this function must not.
    events_open = [_event(0.0, "HIT"), _event(1.0, "MISS"), _event(2.0, "HIT"), _event(3.0, "HIT")]
    t_first_hit, n_hits = _open_rally_at_end(events_open)
    assert t_first_hit == 2.0
    assert n_hits == 2

    # No events at all -> no open rally.
    assert _open_rally_at_end([]) == (None, 0)


def test_segment_rallies_time_limited_drops_trailing_open_rally() -> None:
    # Mirrors s02_behaviour.segment_rallies's own declared contract.
    events = [_event(0.0, "HIT"), _event(1.0, "MISS"), _event(2.0, "HIT"), _event(3.0, "HIT")]
    rallies = _segment_rallies_time_limited(events)
    assert len(rallies) == 1
    assert rallies[0].n_hits == 1
    assert rallies[0].duration_s == pytest.approx(1.0)


def test_windows_time_limited_fixed_offsets() -> None:
    w = _windows_time_limited(100.0, analysis_window_s=2700.0, t1=(0, 600), t2=(2100, 2700))
    assert w["full"] == (100.0, 2800.0)
    assert w["T1"] == (100.0, 700.0)
    assert w["T2"] == (2200.0, 2800.0)


def test_metric_functions_time_limited_na_on_zero_rally() -> None:
    from cl1.s01_extract import _TimeLimitedRally

    assert math.isnan(_metric_hit_miss_time_limited([]))
    assert math.isnan(_metric_longest_rally_time_limited([]))
    assert math.isnan(_metric_ace_ratio_time_limited([], ace_max_hits=0))

    rallies = [_TimeLimitedRally(0.0, 1.0, 3), _TimeLimitedRally(1.0, 2.0, 0)]
    assert _metric_hit_miss_time_limited(rallies) == pytest.approx(1.5)  # 3 hits / 2 miss
    assert _metric_longest_rally_time_limited(rallies) == 3.0
    assert _metric_ace_ratio_time_limited(rallies, ace_max_hits=0) == pytest.approx(0.5)  # 1 ace / 2


# _read_one_time_limited_phase - readability classification


def _fake_attrs(session_index: int) -> dict:
    return {
        "channel_count": 64,
        "sampling_frequency": 1.0,
        # duration_frames=1000 / start_timestamp,end_timestamp far away and
        # disjoint from [0, 1000] on purpose: the fixture's raw
        # tick timestamps (0..n-1, n up to a few hundred) must reconcile
        # unambiguously as "relative". Identical/overlapping absolute and
        # relative ranges make TimestampBase raise on ambiguity instead
        # (see test_s01_build_manifest.py's own `_fake_attrs` for the same
        # convention).
        "duration_frames": 1000,
        "duration_seconds": 1000.0,
        "start_timestamp": 100_000,
        "end_timestamp": 101_000,
        "application": {
            "session_index": session_index,
            "layout": "common",
            "up_electrodes": [50, 58],
            "down_electrodes": [48, 56],
            "sensory_electrodes": [8, 9],
            "config": {
                "session_plan": ["game", "rest", "game"], "max_game_time_s": 2700.0,
                "timeout_s": 9000.0, "update_frequency_hz": 1.0,
            },
        },
    }


def _fake_ticks_raw(n: int = 6) -> list[tuple[int, dict]]:
    ball_state = {"y": 1.0, "expected_hit_pos_y": 9.0}
    paddle_state = {"y": 2.0, "height": 4.0, "y_vel": 0.0}
    states = ["IN_PLAY", "BALL_HIT_PADDLE", "IN_PLAY", "BALL_MISS", "IN_PLAY", "POST_GAME"]
    return [
        (t, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": states[t % len(states)]})
        for t in range(n)
    ]


def _empty_raw_event_table() -> RawEventTable:
    return RawEventTable(timestamp=np.array([], dtype=np.int64), channel=np.array([], dtype=np.uint8))


def test_read_one_time_limited_phase_readable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(), _empty_raw_event_table(),
            _fake_ticks_raw(), _fake_attrs(session_index=2), [],
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)
    status, error, payload = _read_one_time_limited_phase(Path("fake.h5"), expected_channels=_EXPECTED_CHANNELS)
    assert status == "readable"
    assert error is None
    assert payload["phase"] == "G2"
    assert payload["session_index"] == 2
    assert len(payload["ticks"]) == 6
    assert len(payload["events"]) == 2  # one HIT transition, one MISS transition
    assert payload["update_frequency_hz"] == pytest.approx(1.0)


def test_read_one_time_limited_phase_unreadable_on_any_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_recording(path: Path):
        raise OSError("unable to open file (file signature not found)")

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)
    status, error, payload = _read_one_time_limited_phase(Path("fake.h5"), expected_channels=_EXPECTED_CHANNELS)
    assert status == "unreadable"
    assert "OSError" in error
    assert payload is None


def test_read_one_time_limited_phase_truncated_on_zero_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_recording(path: Path):
        return (_empty_raw_event_table(), _empty_raw_event_table(), [], _fake_attrs(session_index=2), [])

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)
    status, error, payload = _read_one_time_limited_phase(Path("fake.h5"), expected_channels=_EXPECTED_CHANNELS)
    assert status == "truncated"
    assert payload is None


def test_read_one_time_limited_phase_no_repair_attempted(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable file is never retried or patched, only classified."""
    calls = []

    def fake_read_recording(path: Path):
        calls.append(path)
        raise RuntimeError("HDF5 file truncated")

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)
    _read_one_time_limited_phase(Path("fake.h5"), expected_channels=_EXPECTED_CHANNELS)
    assert len(calls) == 1  # exactly one attempt, no retry


# _time_limited_phase_row - the three window cases

_ROW_KWARGS = dict(
    analysis_window_s=2700.0, tol_px=2.0, endstop_low=0.0, endstop_high=225.0, long_tail_threshold_s=600.0,
    min_episode_ticks=3,
)


def _ticks(times_and_positions: list[tuple[float, float]]) -> list[GamestateTick]:
    return [
        GamestateTick(
            timestamp_s=t, game_state="IN_PLAY", ball_y=1.0, paddle_y_raw=y,
            paddle_centre_y=y + 1.0, paddle_y_vel_px_per_frame=0.0, expected_hit_pos_y_px=1.0,
        )
        for t, y in times_and_positions
    ]


def test_time_limited_phase_row_unreadable_short_circuits() -> None:
    row = _time_limited_phase_row("folder-A", "unreadable", "OSError: boom", None, **_ROW_KWARGS)
    assert row.readable_status == "unreadable"
    assert row.phase is None
    assert row.stereotypy_window == "not_applicable"
    assert row.stereotypy_na_reason == "unreadable"
    assert row.paddle_immobile_fraction is None


def test_time_limited_phase_row_g2_final_open_rally() -> None:
    # G2 killed mid-rally: two HITs accumulated after the last MISS, file
    # ends there (no closing MISS) -> "final_open_rally".
    events = [_event(0.0, "HIT"), _event(1.0, "MISS", ball_y=5.0), _event(50.0, "HIT", ball_y=9.0, paddle_y_raw=0.0),
              _event(52.0, "HIT", ball_y=9.5, paddle_y_raw=0.0)]
    ticks = _ticks([(0.0, 10.0), (25.0, 10.0), (50.0, 0.0), (52.0, 0.0), (55.0, 0.0)])
    payload = {"phase": "G2", "ticks": ticks, "events": events, "session_index": 2}

    row = _time_limited_phase_row("folder-A", "readable", None, payload, **_ROW_KWARGS)
    assert row.phase == "G2"
    assert row.n_hit == 3
    assert row.n_miss == 1
    assert row.stereotypy_window == "final_open_rally"
    assert row.open_rally_duration_s == pytest.approx(55.0 - 50.0)
    assert row.open_rally_n_hits == 2
    # Window ticks are those in [50.0, 55.0]: three ticks, all at
    # paddle_y_raw=0.0 (the endstop) -> fully immobile, fully at endstop.
    assert row.paddle_immobile_fraction == pytest.approx(1.0)
    assert row.endstop_fraction == pytest.approx(1.0)
    assert row.endstop_which == "0"
    # Both window HITs land at ball_y in {9.0, 9.5}, within tol_px=2.0 of
    # each other -> a run of 2.
    assert row.ball_impact_max_run == 2


def test_time_limited_phase_row_g2_no_open_rally() -> None:
    # G2 ends cleanly on a MISS -> nothing to characterize.
    events = [_event(0.0, "HIT"), _event(1.0, "MISS")]
    ticks = _ticks([(0.0, 10.0), (1.0, 10.0)])
    payload = {"phase": "G2", "ticks": ticks, "events": events, "session_index": 2}

    row = _time_limited_phase_row("folder-A", "readable", None, payload, **_ROW_KWARGS)
    assert row.stereotypy_window == "not_applicable"
    assert row.stereotypy_na_reason == "no_open_rally"
    assert row.open_rally_duration_s is None
    assert row.paddle_immobile_fraction is None


def test_time_limited_phase_row_g1_long_tail() -> None:
    # G1 ran to 3400 s -> tail_s = 700 > 600 -> "tail_gt_600s", window =
    # [2700, 3400].
    events = [_event(10.0, "HIT"), _event(20.0, "MISS"), _event(2750.0, "HIT", ball_y=3.0)]
    # The window is [2700, 3400] inclusive on both ends, so the tick at
    # t=2700 is itself part of the window. It is already at the tail
    # position (0.0), so the whole window reads as uniformly immobile.
    ticks = _ticks([(0.0, 5.0), (2700.0, 0.0), (2750.0, 0.0), (3000.0, 0.0), (3400.0, 0.0)])
    payload = {"phase": "G1", "ticks": ticks, "events": events, "session_index": 0}

    row = _time_limited_phase_row("folder-A", "readable", None, payload, **_ROW_KWARGS)
    assert row.phase == "G1"
    assert row.stereotypy_window == "tail_gt_600s"
    assert row.duration_s == pytest.approx(3400.0)
    # n_miss_after_2700s: the 2750s HIT is not a MISS, so still 0 here.
    assert row.n_miss_after_2700s == 0
    assert row.paddle_immobile_fraction == pytest.approx(1.0)  # all window ticks at y=0.0


def test_time_limited_phase_row_g1_short_tail_not_applicable() -> None:
    # G1 ran to 2750 s -> tail_s = 50 <= 600 -> not_applicable.
    events = [_event(10.0, "HIT"), _event(20.0, "MISS")]
    ticks = _ticks([(0.0, 5.0), (2700.0, 5.0), (2750.0, 5.0)])
    payload = {"phase": "G1", "ticks": ticks, "events": events, "session_index": 0}

    row = _time_limited_phase_row("folder-A", "readable", None, payload, **_ROW_KWARGS)
    assert row.stereotypy_window == "not_applicable"
    assert row.stereotypy_na_reason == "tail_le_600s"


def test_time_limited_phase_row_g1_no_tail_at_all() -> None:
    # G1 never even reached 2700 s.
    events = [_event(10.0, "HIT"), _event(20.0, "MISS")]
    ticks = _ticks([(0.0, 5.0), (100.0, 5.0)])
    payload = {"phase": "G1", "ticks": ticks, "events": events, "session_index": 0}

    row = _time_limited_phase_row("folder-A", "readable", None, payload, **_ROW_KWARGS)
    assert row.stereotypy_window == "not_applicable"
    assert row.stereotypy_na_reason == "no_tail"


# _time_limited_long_rows


def test_time_limited_long_rows_shape_and_values() -> None:
    def _make_payload(phase: str, idx: int) -> dict:
        events = [_event(10.0, "HIT"), _event(20.0, "MISS"), _event(30.0, "HIT"), _event(50.0, "MISS")]
        ticks = _ticks([(0.0, 5.0), (2700.0, 5.0)])
        return {"phase": phase, "ticks": ticks, "events": events, "session_index": idx}

    payloads = {"G1": _make_payload("G1", 0), "REST": _make_payload("REST", 1), "G2": _make_payload("G2", 2)}
    rows = _time_limited_long_rows(
        "folder-A", payloads, analysis_window_s=2700.0, t1_bounds=(0, 600), t2_bounds=(2100, 2700), ace_max_hits=0,
    )
    df = pd.DataFrame(rows)
    assert len(df) == 3 * 3 * 3  # 3 phases x 3 windows x 3 metrics
    assert set(df["phase"]) == {"G1", "REST", "G2"}
    assert set(df["window"]) == {"full", "T1", "T2"}
    assert set(df["metric"]) == {"hit_miss", "longest_rally", "ace_ratio"}
    assert (df["folder_utc"] == "folder-A").all()
    # "full" window [0, 2700) sees both rallies (miss at 20 and 50);
    # "T1" [0, 600) sees only the first.
    full_hm = df[(df["phase"] == "G1") & (df["window"] == "full") & (df["metric"] == "hit_miss")]["value"].iloc[0]
    assert full_hm == pytest.approx(1.0)  # 2 hits / 2 miss
    t1_hm = df[(df["phase"] == "G1") & (df["window"] == "T1") & (df["metric"] == "hit_miss")]["value"].iloc[0]
    assert t1_hm == pytest.approx(1.0)  # 1 hit / 1 miss


# The launches, chosen from attempt_ledger.csv


def _write_ledger(out_dir: Path, rows: list[tuple[str, str, str]]) -> None:
    """A minimal diagnostics/attempt_ledger.csv: folder_utc,
    termination_cause and session_day_outcome are the columns read."""
    diagnostics = out_dir / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["folder_utc", "termination_cause", "session_day_outcome"]).to_csv(
        diagnostics / "attempt_ledger.csv", index=False
    )


def test_time_limited_folders_are_the_run_time_limit_rows_of_the_ledger() -> None:
    rows = [
        {"folder_utc": "b", "termination_cause": "run_time_limit_G2_incomplete", "session_day_outcome": "completed"},
        {"folder_utc": "a", "termination_cause": "run_time_limit_G2_windows_complete", "session_day_outcome": "not_completed"},
        {"folder_utc": "c", "termination_cause": "completed_analysed", "session_day_outcome": "completed"},
        {"folder_utc": "d", "termination_cause": "recording_error_end_G1", "session_day_outcome": "completed"},
    ]
    assert _time_limited_folders(rows) == ["a", "b"]
    assert s01_extract._lock_characterisation_folders(rows) == ["a"]


def test_main_time_limited_launches_needs_the_attempt_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s01_extract, "_load_h5_root", lambda: tmp_path)
    monkeypatch.setattr(s01_extract, "_DEFAULT_OUTPUT_DIR", tmp_path / "output")
    with pytest.raises(FileNotFoundError, match="run `python cl1/s01_extract.py` first"):
        main_time_limited_launches()


def test_attempt_ledger_without_rows_or_a_column_is_refused(tmp_path: Path) -> None:
    """A ledger with its header only, or without a column read here, stops
    the option runs instead of giving tables of one empty line."""
    path = tmp_path / "attempt_ledger.csv"
    path.write_text("folder_utc,termination_cause,session_day_outcome\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 rows"):
        s01_extract._read_attempt_ledger_rows(path)
    path.write_text("folder_utc,termination_cause\nf,completed_analysed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="session_day_outcome"):
        s01_extract._read_attempt_ledger_rows(path)


def test_option_runs_write_headers_when_the_ledger_selects_no_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A campaign with no launch stopped by the run-time limit gives tables
    with their header and no row."""
    monkeypatch.setattr(s01_extract, "_load_h5_root", lambda: tmp_path / "h5root")
    out_dir = tmp_path / "output"
    _write_ledger(out_dir, [("f", "completed_analysed", "completed")])
    monkeypatch.setattr(s01_extract, "_DEFAULT_OUTPUT_DIR", out_dir)
    main_time_limited_launches()
    s01_extract.main_lock_characterisation()
    diagnostics = out_dir / "diagnostics"
    headers = {
        "time_limited_launches.csv": [f.name for f in fields(TimeLimitedPhaseRow)],
        "time_limited_launches_long.csv": list(s01_extract._TIME_LIMITED_LONG_COLUMNS),
        "lock_characterisation.csv": [f.name for f in fields(s01_extract.LockCharacterisationRow)],
    }
    for name, columns in headers.items():
        assert (diagnostics / name).read_text(encoding="utf-8") == ",".join(columns) + "\n"


# main_time_limited_launches - end-to-end with a synthetic 2-folder corpus


def test_main_time_limited_launches_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder_a = "2026-04-24_08-29-43.714+00-00"  # will read as "complete" (all >= design analysis_window_s)
    folder_b = "2026-04-26_17-15-32.177+00-00"  # G2 will be short -> incomplete triplet

    h5_root = tmp_path / "h5root"
    for folder in (folder_a, folder_b):
        (h5_root / folder).mkdir(parents=True)
        for phase_file, session_index in (("g1.h5", 0), ("rest.h5", 1), ("g2.h5", 2)):
            (h5_root / folder / phase_file).write_bytes(b"dummy")

    design_text = s01_extract._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8")

    def _fake_read_recording(path: Path):
        session_index = {"g1.h5": 0, "rest.h5": 1, "g2.h5": 2}[path.name]
        folder = path.parent.name
        if folder == folder_b and session_index == 2:
            n_ticks = 3  # short G2 -> "incomplete" triplet
        else:
            n_ticks = 30
        ticks_raw = _fake_ticks_raw(n=n_ticks)
        return (
            _empty_raw_event_table(), _empty_raw_event_table(),
            ticks_raw, _fake_attrs(session_index=session_index), [],
        )

    monkeypatch.setattr(s01_extract, "read_recording", _fake_read_recording)
    monkeypatch.setattr(s01_extract, "_load_h5_root", lambda: h5_root)
    out_dir = tmp_path / "output"
    _write_ledger(out_dir, [
        (folder_a, "run_time_limit_G2_windows_complete", "completed"),
        (folder_b, "run_time_limit_G2_incomplete", "not_completed"),
        ("2026-04-24_15-48-05.033+00-00", "completed_analysed", "completed"),
    ])
    monkeypatch.setattr(s01_extract, "_DEFAULT_OUTPUT_DIR", out_dir)

    # Shrink the analysis window (2700 s in design.yaml) and the T1 and T2
    # windows so the synthetic ~30-tick phases can cross them, rather than
    # faking hundreds of thousands of ticks. Everything else (ace_max_hits,
    # QC thresholds) is the real configuration.
    import yaml
    design = yaml.safe_load(design_text)
    design["windows"]["analysis_window_s"] = 5
    design["windows"]["t1"] = [0, 2]
    design["windows"]["t2"] = [3, 5]
    fake_design_path = tmp_path / "design.yaml"
    fake_design_path.write_text(yaml.safe_dump(design), encoding="utf-8")
    monkeypatch.setattr(s01_extract, "_DEFAULT_DESIGN_YAML_PATH", fake_design_path)

    main_time_limited_launches()

    main_csv = out_dir / "diagnostics" / "time_limited_launches.csv"
    long_csv = out_dir / "diagnostics" / "time_limited_launches_long.csv"
    assert main_csv.exists()
    assert long_csv.exists()

    main_df = pd.read_csv(main_csv)
    assert len(main_df) == 6  # 2 folders x 3 phases
    assert set(main_df["readable_status"]) == {"readable"}
    assert set(main_df["folder_utc"]) == {folder_a, folder_b}

    long_df = pd.read_csv(long_csv)
    assert list(long_df.columns) == list(s01_extract._TIME_LIMITED_LONG_COLUMNS)
    # Only folder_a has all three phases >= the (shrunk) analysis_window_s.
    assert set(long_df["folder_utc"]) == {folder_a}
    assert len(long_df) == 3 * 3 * 3  # 3 phases x 3 windows x 3 metrics, folder_a only


def test_payloads_by_phase_stops_on_a_phase_in_two_files() -> None:
    """A second file of the same phase would silently replace the first."""
    with pytest.raises(ValueError, match="two .h5 files hold phase G1"):
        s01_extract._payloads_by_phase("f", [{"phase": "G1"}, {"phase": "REST"}, {"phase": "G1"}])


def test_main_time_limited_launches_stops_on_a_missing_phase_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A launch with two .h5 files instead of three would give two rows
    instead of three, with no error."""
    folder = "2026-04-24_08-29-43.714+00-00"
    h5_root = tmp_path / "h5root"
    (h5_root / folder).mkdir(parents=True)
    for name in ("g1.h5", "rest.h5"):
        (h5_root / folder / name).write_bytes(b"dummy")
    monkeypatch.setattr(s01_extract, "_load_h5_root", lambda: h5_root)
    _write_ledger(tmp_path / "output", [(folder, "run_time_limit_G2_windows_complete", "completed")])
    monkeypatch.setattr(s01_extract, "_DEFAULT_OUTPUT_DIR", tmp_path / "output")
    with pytest.raises(ValueError, match="2 .h5 files, expected one per phase"):
        main_time_limited_launches()
