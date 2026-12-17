"""Unit tests of the lock characterisation, `python cl1/s01_extract.py
--lock-characterisation`. It lives inside s01_extract.py, like the
time-limited launches it reuses, because it reads .h5 files and only
s01_extract may import `cl`.

This feature never touches manifest.parquet, events/ticks/game_events
parquet, long.csv, results.csv or attempt_ledger.csv. It writes only
`diagnostics/lock_characterisation.csv`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cl1.s01_extract as s01_extract
from cl1.s01_extract import (
    GameEvent,
    GamestateTick,
    RawEventTable,
    _lock_characterisation_row,
    main_lock_characterisation,
)


def _event(t: float, kind: str, ball_y: float = 1.0, paddle_y_raw: float = 2.0) -> GameEvent:
    return GameEvent(
        timestamp_s=t, kind=kind, ball_y=ball_y, paddle_y_raw=paddle_y_raw,
        paddle_centre_y=paddle_y_raw + 1.0, expected_hit_pos_y_px=1.0,
    )


def _ticks(times: list[float]) -> list[GamestateTick]:
    return [
        GamestateTick(
            timestamp_s=t, game_state="IN_PLAY", ball_y=1.0, paddle_y_raw=0.0,
            paddle_centre_y=1.0, paddle_y_vel_px_per_frame=0.0, expected_hit_pos_y_px=1.0,
        )
        for t in times
    ]


# _lock_characterisation_row


def test_lock_characterisation_row_unreadable_short_circuits() -> None:
    row = _lock_characterisation_row(
        "2026-04-30_10-49-29.703+00-00", "unreadable", "OSError: boom", None,
        run_end_minus_timeout_s=None,
    )
    assert row.session_day_utc == "2026-04-30"
    assert row.phase is None
    assert row.phase_duration_s is None
    assert row.tick_coverage is None
    assert row.max_tick_gap_s is None
    assert row.last_event_is_miss is None
    assert row.run_end_minus_timeout_s is None
    assert row.na_reason == "unreadable"


def test_lock_characterisation_row_no_miss_in_phase() -> None:
    # A phase with no MISS at all has no anchor for a terminal exchange,
    # but the phase was closed mid-exchange (last event is a HIT), and
    # tick_coverage/max_tick_gap_s/run_end_minus_timeout_s stay populated.
    events = [_event(0.0, "HIT")]
    ticks = _ticks([0.0, 10.0])
    payload = {
        "phase": "G1", "ticks": ticks, "events": events, "session_index": 0,
        "update_frequency_hz": 1.0,
    }

    row = _lock_characterisation_row("folder-A", "readable", None, payload, run_end_minus_timeout_s=-5.0)
    assert row.phase == "G1"
    assert row.phase_duration_s == pytest.approx(10.0)
    assert row.tick_coverage == pytest.approx(2 / (10.0 * 1.0))
    assert row.max_tick_gap_s == pytest.approx(10.0)
    assert row.last_event_is_miss is False
    assert row.t_last_miss_s is None
    assert row.terminal_exchange_s is None
    assert row.run_end_minus_timeout_s == pytest.approx(-5.0)
    assert row.na_reason == "no_miss_in_phase"


def test_lock_characterisation_row_no_game_events_in_phase() -> None:
    ticks = _ticks([0.0, 5.0, 10.0])
    payload = {
        "phase": "G1", "ticks": ticks, "events": [], "session_index": 0,
        "update_frequency_hz": 1.0,
    }

    row = _lock_characterisation_row("folder-A", "readable", None, payload, run_end_minus_timeout_s=1.0)
    assert row.phase_duration_s == pytest.approx(10.0)
    assert row.tick_coverage == pytest.approx(3 / 10.0)
    assert row.max_tick_gap_s == pytest.approx(5.0)
    assert row.last_event_is_miss is None
    assert row.run_end_minus_timeout_s == pytest.approx(1.0)
    assert row.na_reason == "no_game_events_in_phase"


def test_lock_characterisation_row_terminal_exchange_locked_at_one_point() -> None:
    # Last MISS at t=20; two trailing HITs at the same ball_y/paddle
    # position (a locked exchange) before the phase's own duration
    # limit ends it at t=9000.
    events = [
        _event(1.0, "HIT"),
        _event(20.0, "MISS", ball_y=5.0),
        _event(60.0, "HIT", ball_y=9.0, paddle_y_raw=3.0),
        _event(62.0, "HIT", ball_y=9.0, paddle_y_raw=3.0),
    ]
    ticks = _ticks([0.0, 20.0, 60.0, 62.0, 9000.0])
    payload = {
        "phase": "G2", "ticks": ticks, "events": events, "session_index": 2,
        "update_frequency_hz": 1.0,
    }

    row = _lock_characterisation_row("folder-A", "readable", None, payload, run_end_minus_timeout_s=0.0)
    assert row.phase_duration_s == pytest.approx(9000.0)
    assert row.tick_coverage == pytest.approx(5 / 9000.0)
    assert row.max_tick_gap_s == pytest.approx(9000.0 - 62.0)
    assert row.last_event_is_miss is False  # ends on the 2nd trailing HIT
    assert row.t_last_miss_s == pytest.approx(20.0)
    assert row.terminal_exchange_s == pytest.approx(9000.0 - 20.0)
    # Both trailing HITs share the same paddle_centre_y: a single position.
    assert row.terminal_paddle_y_n_unique == 1
    assert row.run_end_minus_timeout_s == pytest.approx(0.0)
    assert row.na_reason is None


def test_lock_characterisation_row_terminal_exchange_no_trailing_hits() -> None:
    # Phase ends right on the last MISS itself: zero is a real, reported
    # count, never turned into an na_reason.
    events = [_event(1.0, "HIT"), _event(20.0, "MISS")]
    ticks = _ticks([0.0, 20.0, 9000.0])
    payload = {
        "phase": "REST", "ticks": ticks, "events": events, "session_index": 1,
        "update_frequency_hz": 1.0,
    }

    row = _lock_characterisation_row("folder-A", "readable", None, payload, run_end_minus_timeout_s=0.0)
    assert row.last_event_is_miss is True  # phase ends right on the last MISS
    assert row.terminal_exchange_s == pytest.approx(9000.0 - 20.0)
    assert row.terminal_paddle_y_n_unique == 0
    assert row.na_reason is None


def test_lock_characterisation_row_terminal_exchange_varied_positions() -> None:
    # Trailing HITs at different paddle positions: n_unique > 1.
    events = [
        _event(1.0, "HIT"),
        _event(20.0, "MISS"),
        _event(60.0, "HIT", ball_y=9.0, paddle_y_raw=3.0),
        _event(62.0, "HIT", ball_y=11.0, paddle_y_raw=5.0),
    ]
    ticks = _ticks([0.0, 20.0, 60.0, 62.0])
    payload = {
        "phase": "G2", "ticks": ticks, "events": events, "session_index": 2,
        "update_frequency_hz": 1.0,
    }

    row = _lock_characterisation_row("folder-A", "readable", None, payload, run_end_minus_timeout_s=0.0)
    assert row.terminal_paddle_y_n_unique == 2


# main_lock_characterisation - end to end


def _fake_attrs(session_index: int) -> dict:
    return {
        "channel_count": 64,
        "sampling_frequency": 1.0,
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


def test_main_lock_characterisation_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder_a = "2026-04-30_10-49-29.703+00-00"
    folder_b = "2026-05-02_07-05-50.711+00-00"

    h5_root = tmp_path / "h5root"
    for folder in (folder_a, folder_b):
        (h5_root / folder).mkdir(parents=True)
        for phase_file, session_index in (("g1.h5", 0), ("rest.h5", 1), ("g2.h5", 2)):
            (h5_root / folder / phase_file).write_bytes(b"dummy")

    def _fake_read_recording(path: Path):
        session_index = {"g1.h5": 0, "rest.h5": 1, "g2.h5": 2}[path.name]
        return (
            _empty_raw_event_table(), _empty_raw_event_table(),
            _fake_ticks_raw(), _fake_attrs(session_index=session_index), [],
        )

    monkeypatch.setattr(s01_extract, "read_recording", _fake_read_recording)
    monkeypatch.setattr(s01_extract, "_load_h5_root", lambda: h5_root)
    out_dir = tmp_path / "output"
    # The ledger written by main(): the two launches on session-days not
    # completed, and a launch relaunched the same day, which is left out.
    (out_dir / "diagnostics").mkdir(parents=True)
    ledger_path = out_dir / "diagnostics" / "attempt_ledger.csv"
    pd.DataFrame(
        [
            (folder_a, "run_time_limit_G2_windows_complete", "not_completed"),
            (folder_b, "run_time_limit_G2_incomplete", "not_completed"),
            ("2026-04-24_08-29-43.714+00-00", "run_time_limit_G2_windows_complete", "completed"),
        ],
        columns=["folder_utc", "termination_cause", "session_day_outcome"],
    ).to_csv(ledger_path, index=False)
    ledger_bytes = ledger_path.read_bytes()
    monkeypatch.setattr(s01_extract, "_DEFAULT_OUTPUT_DIR", out_dir)

    main_lock_characterisation()

    out_csv = out_dir / "diagnostics" / "lock_characterisation.csv"
    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert len(df) == 6  # 2 folders x 3 phases
    assert set(df["folder_utc"]) == {folder_a, folder_b}
    assert set(df["session_day_utc"]) == {"2026-04-30", "2026-05-02"}
    # The run-time limit condition: one run_end_minus_timeout_s value per folder, shared by
    # all 3 of its rows, and never null (both fixture folders have a
    # complete, readable G1/REST/G2 triplet).
    assert df["run_end_minus_timeout_s"].notna().all()
    for folder_utc in (folder_a, folder_b):
        assert df.loc[df["folder_utc"] == folder_utc, "run_end_minus_timeout_s"].nunique() == 1
    # The gamestate condition: tick_coverage and max_tick_gap_s filled on every row.
    assert df["tick_coverage"].notna().all()
    assert df["max_tick_gap_s"].notna().all()
    # Writes none of the other pipeline outputs.
    assert not (out_dir / "manifest.parquet").exists()
    assert not (out_dir / "long.csv").exists()
    assert not (out_dir / "results.csv").exists()
    assert ledger_path.read_bytes() == ledger_bytes
