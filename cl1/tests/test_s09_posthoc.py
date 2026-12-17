"""Tests for s09_posthoc: each function on small inputs with known answers,
and the whole stage on a synthetic output folder."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import cl1.s05_stats as s05_stats
import cl1.s09_posthoc as s09

_DESIGN = yaml.safe_load((Path(s09.__file__).parent / "design.yaml").read_text(encoding="utf-8"))
_SERVE_CFG = _DESIGN["posthoc"]["serve_angles"]
_PULSE_CFG = _DESIGN["posthoc"]["post_pulse_profile"]


# shared helpers


@pytest.mark.parametrize(
    "x",
    [
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 10.0],
        [0.3, -0.1, 0.25, 0.0, 0.07, -0.02],
        list(np.random.default_rng(7).normal(size=26)),
    ],
)
def test_hodges_lehmann_matches_s05_on_the_same_vectors(x: list[float]) -> None:
    d = np.asarray(x, dtype=float)
    assert np.array_equal(s09._walsh_averages(d), s05_stats._walsh_averages(d))
    assert s09.hodges_lehmann_point(d) == float(np.median(s05_stats._walsh_averages(d)))


def test_hodges_lehmann_drops_missing_values_and_refuses_an_empty_vector() -> None:
    assert s09.hodges_lehmann_point(np.array([1.0, np.nan, 3.0])) == 2.0
    with pytest.raises(ValueError, match="empty"):
        s09.hodges_lehmann_point(np.array([np.nan]))


def test_values_frame_keeps_counts_as_integers(tmp_path: Path) -> None:
    rows = [
        s09.value_row("count", np.int64(2309), 52, "a.csv", "a count"),
        s09.value_row("share", np.float64(0.25), 52, "a.csv", "a share"),
        s09.value_row("zero", 0.0, 52, "a.csv", "a measured zero"),
    ]
    path = tmp_path / "values.csv"
    s09.write_csv(s09.values_frame(rows), path)
    text = path.read_bytes().decode()
    assert "\r" not in text
    assert "count,2309,52" in text and "share,0.25,52" in text and "zero,0.0,52" in text


def test_values_frame_refuses_booleans_and_duplicate_names() -> None:
    with pytest.raises(TypeError):
        s09.values_frame([s09.value_row("flag", True, 1, "a", "b")])
    with pytest.raises(ValueError, match="duplicate"):
        s09.values_frame([s09.value_row("x", 1, 1, "a", "b"), s09.value_row("x", 2, 1, "a", "b")])


def test_session_number() -> None:
    assert s09.session_number(pd.Series(["pong_001", "pong_026"])).tolist() == [1, 26]


# detection profile after a pulse


def test_pulse_delay_counts_and_exposure() -> None:
    edges_s = np.arange(0.0, 0.0205, 0.0005)
    counts, exposure = s09.pulse_delay_counts_and_exposure(np.array([0.0103]), np.array([0.0]), 0.0, 1.0, edges_s)
    assert counts.sum() == 1 and counts[20] == 1
    assert np.allclose(exposure, 0.0005)


def test_pulse_delay_counts_without_pulses_are_zero() -> None:
    counts, exposure = s09.pulse_delay_counts_and_exposure(np.array([0.1]), np.array([]), 0.0, 1.0, np.arange(0, 0.01, 0.001))
    assert counts.sum() == 0 and exposure.sum() == 0


def test_pulse_delays_in_samples_skip_events_before_the_first_pulse() -> None:
    delays = s09.pulse_delays_in_samples(np.array([0.5, 1.0054, 2.01048]), np.array([1.0, 2.0]), 25_000.0)
    assert delays.tolist() == [135, 262]


def test_events_per_sample() -> None:
    delays = np.array([239, 240, 250, 265, 266, 279, 280])
    # [9.6, 10.2) ms = samples [240, 255): 2 events over 15 samples
    assert s09.events_per_sample(delays, 9.6, 10.2, 25_000.0) == pytest.approx(2 / 15)


def test_first_jump_sample() -> None:
    hist = np.full(400, 10.0)
    hist[262] = 13.0
    assert s09.first_jump_sample(hist, (252, 300), 12, 1.2) == 262
    assert s09.first_jump_sample(np.full(400, 10.0), (252, 300), 12, 1.2) is None


def test_band_names() -> None:
    assert [s09._band_name(*b) for b in _PULSE_CFG["relative_rate_bands_ms"]] == [
        "relative_rate_0_5ms",
        "relative_rate_5_10p5ms",
        "relative_rate_10p5_20ms",
    ]


# serve angles


def _triangle(n: int, step: float, lo: float = 20.0, hi: float = 430.0) -> np.ndarray:
    """A ball bouncing between two walls at a constant vertical speed."""
    span = hi - lo
    raw = (np.arange(n) * step) % (2 * span)
    return lo + np.where(raw <= span, raw, 2 * span - raw)


def test_rally_angle_from_a_constant_vertical_speed() -> None:
    ts = np.round(np.arange(0.0, 40.0, 0.01), 2)
    ticks = pd.DataFrame({"timestamp_s": ts, "ball_y": _triangle(len(ts), 0.5)})
    game = pd.DataFrame({"timestamp_s": [30.0], "kind": ["MISS"]})
    (row,) = s09.rally_angles(ticks, game, _SERVE_CFG)
    assert row["hits"] == 0
    assert row["theta_deg"] == pytest.approx(np.degrees(np.arctan(0.5 / 0.9)))
    assert row["dtheta_deg"] == pytest.approx(row["theta_deg"] - 32.55)


def test_rally_angle_not_measured_on_a_short_window() -> None:
    """After a MISS the window opens after_previous_miss_s later: an ace
    0.4 s after that leaves too few ticks."""
    ts = np.round(np.arange(0.0, 11.0, 0.01), 2)
    ticks = pd.DataFrame({"timestamp_s": ts, "ball_y": _triangle(len(ts), 0.5)})
    game = pd.DataFrame({"timestamp_s": [1.0, 1.0 + _SERVE_CFG["after_previous_miss_s"] + 0.4], "kind": ["MISS", "MISS"]})
    first, second = s09.rally_angles(ticks, game, _SERVE_CFG)
    assert not np.isnan(first["theta_deg"])
    assert np.isnan(second["theta_deg"])


def test_first_serve_window_opens_at_the_first_tick() -> None:
    """No punishment or pause precedes the first rally of a phase: an ace
    9.51 s after the first tick (pong_016, Rest and G2) is measured."""
    ts = np.round(np.arange(0.0, 9.6, 0.01), 2)
    ticks = pd.DataFrame({"timestamp_s": ts, "ball_y": _triangle(len(ts), 0.5)})
    game = pd.DataFrame({"timestamp_s": [9.51], "kind": ["MISS"]})
    (row,) = s09.rally_angles(ticks, game, _SERVE_CFG)
    assert row["theta_deg"] == pytest.approx(np.degrees(np.arctan(0.5 / 0.9)))


def test_longest_impact_run_is_anchored_on_the_first_impact() -> None:
    game = pd.DataFrame(
        {"timestamp_s": [1.0, 2.0, 3.0, 4.0, 5.0], "kind": ["HIT"] * 5, "ball_y": [10.0, 11.0, 12.5, 30.0, 30.5]}
    )
    assert s09.longest_impact_run(game, 2.0) == (2, 1.0)


def test_longest_impact_run_may_start_at_any_hit_as_in_s07() -> None:
    """The run of 3 starts at the second HIT, inside the first run of 2."""
    from cl1.s07_paddle_diagnostics import same_position_runs

    ball_y = [3.5, 1.5, 1.0, 1.0]
    game = pd.DataFrame({"timestamp_s": [1.0, 2.0, 3.0, 4.0], "kind": ["HIT"] * 4, "ball_y": ball_y})
    assert s09.longest_impact_run(game, 2.0) == (same_position_runs(ball_y, 2.0), 2.0) == (3, 2.0)


def test_attach_rally_start_matches_on_the_rally_end() -> None:
    angles = pd.DataFrame({"measure_id": ["p", "p"], "phase": ["G1", "G1"], "rally_index": [0, 1], "t_miss_s": [130.0, 3000.0]})
    rallies = pd.DataFrame({"measure_id": ["p"], "phase": ["G1"], "t_start_rel_s": [10.0], "duration_s": [19.98]})
    out = s09.attach_rally_start(angles, rallies, {("p", "G1"): 100.0}, 0.05)
    assert out["t_start_rel_s"].iloc[0] == 10.0
    assert np.isnan(out["t_start_rel_s"].iloc[1])


def test_ace_reduction() -> None:
    rallies = pd.DataFrame(
        {
            "measure_id": ["a"] * 4 + ["b"] * 2,
            "phase": ["G1"] * 6,
            "t_start_rel_s": [1.0, 2.0, 2200.0, 2300.0, 5.0, 2500.0],
            "hits": [0, 3, 2, 1, 0, 0],
        }
    )
    assert s09.ace_reduction(rallies, (0.0, 600.0), (2100.0, 2700.0), 0).tolist() == [0.5, 0.0]


def test_same_angle_pairs() -> None:
    long_rallies = pd.DataFrame(
        {"measure_id": ["s", "s", "s"], "phase": ["REST", "G2", "G1"], "hits": [41, 41, 30], "theta_deg": [32.854, 32.8545, 20.0]}
    )
    assert s09.same_angle_pairs(long_rallies, 0.001) == ["s REST and G2: 41 and 41 hits at 32.854 deg"]


def _angles_table() -> pd.DataFrame:
    rows = []
    for k, (session, phase, hits, theta, start) in enumerate(
        [
            ("pong_001", "G1", 0, 32.6, 10.0),
            ("pong_001", "G1", 31, 32.4, 2200.0),
            ("pong_001", "REST", 2, 20.0, 50.0),
            ("pong_001", "G2", 0, 40.0, None),
            ("pong_009", "G1", 1, 32.55, 30.0),
            ("pong_009", "REST", 0, np.nan, 40.0),
            ("pong_009", "G2", 22, 33.0, 60.0),
            ("pong_001", "G1", 0, 15.0, 20.0),
            ("pong_001", "G1", 2, 15.0, 2300.0),
        ]
    ):
        rows.append(
            {
                "measure_id": session,
                "session_number": int(session[-3:]),
                "phase": phase,
                "rally_index": 0,
                "is_first_serve": not any(r["measure_id"] == session and r["phase"] == phase for r in rows),
                "t_start_rel_s": start,
                "in_window": start is not None,
                "t_miss_s": float(k),
                "hits": hits,
                "vy_px_per_tick": np.nan,
                "theta_deg": theta,
                "dtheta_deg": theta - 32.55,
                "drift_px_per_return": np.nan,
                "in_band": bool(abs(theta - 32.55) <= 0.51),
            }
        )
    return pd.DataFrame(rows)


def _values(rows: list[dict]) -> dict:
    return {r["name"]: r["value"] for r in rows}


def test_serve_values() -> None:
    v = _values(s09.serve_values(_angles_table(), _SERVE_CFG, ace_max_hits=0, n_phases=78))
    assert v["rallies_total"] == 8 and v["rallies_angle_measured"] == 7
    assert v["serves_in_band"] == 4 and v["serves_in_band_fraction"] == pytest.approx(4 / 7)
    assert v["hits_total"] == 58 and v["hits_from_band_serves"] == 54
    assert v["rallies_30plus_in_band"] == 1 and v["rallies_20plus_total"] == 2
    assert v["aces_in_band"] == 1
    assert v["first8_band_serves_G1"] == 2 and v["campaign_band_serves_G1"] == 3


def test_serve_values_aces_follow_design_ace_max_hits() -> None:
    """An ace is a rally of at most behaviour.ace_max_hits hits, in
    aces_in_band as in ace_reduction, never a fixed 0."""
    angles = _angles_table()
    band = angles[angles["in_window"] & angles["in_band"]]
    v = _values(s09.serve_values(angles, _SERVE_CFG, ace_max_hits=1, n_phases=78))
    assert v["aces_in_band"] == int((band["hits"] <= 1).sum())
    assert v["aces_in_band"] != int((band["hits"] == 0).sum())


def test_whole_phase_values_count_the_tail() -> None:
    v = _values(s09.whole_phase_values(_angles_table(), _SERVE_CFG, n_phases=78))
    assert v["whole_phase_rallies_total"] == 9
    assert v["whole_phase_rallies_started_in_tail"] == 1
    assert v["whole_phase_rallies_started_in_tail_in_band"] == 0


def test_ace_values_are_point_estimates_and_counts() -> None:
    rows = s09.ace_values(_angles_table(), t1=(0.0, 600.0), t2=(2100.0, 2700.0), ace_max_hits=0)
    names = [r["name"] for r in rows]
    assert names == [
        "ace_reduction_G1_all_HL",
        "ace_reduction_G1_all_n_decrease",
        "ace_reduction_G1_without_band_HL",
        "ace_reduction_G1_without_band_n_decrease",
    ]
    # pong_001: every T1 rally an ace, no T2 rally an ace -> 1.0 with or
    # without the band; pong_009 has no T2 rally -> NaN, dropped
    v = _values(rows)
    assert v["ace_reduction_G1_all_HL"] == 1.0 and v["ace_reduction_G1_without_band_HL"] == 1.0
    assert v["ace_reduction_G1_all_n_decrease"] == 1
    # n counts the sessions with an ace fraction, pong_001 only
    n = {r["name"]: r["n"] for r in rows}
    assert n["ace_reduction_G1_all_HL"] == 1 and n["ace_reduction_G1_all_n_decrease"] == 1


def test_qc_values() -> None:
    angles = _angles_table()
    runs = pd.DataFrame({"measure_id": ["pong_001"], "phase": ["G1"], "ball_impact_run": [4], "run_first_hit_s": [0.5]})
    motor = pd.DataFrame({"measure_id": ["pong_001"], "phase": ["G1"], "ball_impact_run": [4]})
    cfg = {**_SERVE_CFG, "qc_phases": [["pong_001", "G1"]]}
    v = _values(s09.qc_values(angles, runs, motor, cfg))
    assert v["qc_runs_equal_to_package"] == 1
    assert v["qc_run_pong_001_G1"] == 4
    assert v["qc_run_pong_001_G1_serve_theta_deg"] == 32.4


def test_repeat_values() -> None:
    angles = _angles_table()
    long_rallies = angles[angles["hits"] >= 30][["measure_id", "phase", "hits", "theta_deg"]]
    v = _values(s09.repeat_values(angles, long_rallies, _SERVE_CFG))
    assert v["first_serve_same_in_three_phases"] == 0
    assert v["first_serve_not_measured"] == 1
    assert v["rallies_30plus_same_angle_pairs"] == 0


# whole stage on a synthetic output folder


def _synthetic_output(tmp_path: Path) -> Path:
    out = tmp_path / "output"
    (out / "diagnostics").mkdir(parents=True)
    folder, session = "2026-03-28_17-46-32.946+00-00", "pong_001"
    ticks, events, stims, game, rallies, motor = [], [], [], [], [], []
    for k, phase in enumerate(("G1", "REST", "G2")):
        t0 = 1000.0 * (k + 1)
        ts = np.round(t0 + np.arange(0.0, 60.0, 0.01), 2)
        ticks.append(pd.DataFrame({"folder_utc": folder, "measure_id": session, "phase": phase, "timestamp_s": ts, "ball_y": _triangle(len(ts), 0.5)}))
        game.append(
            pd.DataFrame(
                {
                    "measure_id": session,
                    "phase": phase,
                    "timestamp_s": [t0 + 20.0, t0 + 30.0, t0 + 50.0],
                    "kind": ["HIT", "MISS", "MISS"],
                    "ball_y": [100.0, 0.0, 0.0],
                }
            )
        )
        rallies.append(pd.DataFrame({"measure_id": session, "phase": phase, "t_start_rel_s": [0.0, 39.0], "duration_s": [30.0, 11.0]}))
        motor.append(pd.DataFrame({"measure_id": session, "phase": [phase], "ball_impact_run": [1]}))
        if phase != "REST":
            pulses = t0 + np.arange(0.0, 59.0, 0.05)
            stims.append(pd.DataFrame({"folder_utc": folder, "phase": phase, "timestamp_s": pulses}))
            delays = np.tile([0.0060, 0.0080, 0.0120, 0.0250], len(pulses))
            ev = np.repeat(pulses, 4) + delays
            events.append(pd.DataFrame({"folder_utc": folder, "measure_id": session, "phase": phase, "timestamp_s": ev, "channel": 17}))
    pd.concat(ticks).to_parquet(out / "ticks.parquet")
    pd.concat(events).to_parquet(out / "events.parquet")
    pd.concat(stims).to_parquet(out / "stims.parquet")
    pd.concat(game).to_parquet(out / "game_events.parquet")
    pd.concat(rallies).to_csv(out / "rally_durations.csv", index=False)
    pd.concat(motor).to_csv(out / "diagnostics" / "motor_control.csv", index=False)
    return out


def _synthetic_design() -> dict:
    design = copy.deepcopy(_DESIGN)
    design["posthoc"]["serve_angles"]["qc_phases"] = [["pong_001", "G1"]]
    design["windows"]["t1"], design["windows"]["t2"] = [0, 30], [30, 60]
    return design


def test_phase_starts(tmp_path: Path) -> None:
    t0 = s09.phase_starts(_synthetic_output(tmp_path))
    assert t0.sort_values("phase")["t0"].tolist() == [1000.0, 3000.0, 2000.0]


def test_post_pulse_profile_on_synthetic_output(tmp_path: Path) -> None:
    out = _synthetic_output(tmp_path)
    profile, by_phase, values = s09.post_pulse_profile(
        out, cfg=_PULSE_CFG, measuring_ids=_DESIGN["neural"]["channels"]["measuring_ids"], window_s=2700.0
    )
    v = dict(zip(values["name"], values["value"], strict=True))
    assert len(by_phase) == 2 and len(profile) == 500
    assert v["events_within_5ms_after_pulse"] == 0
    assert v["first_delay_samples_min"] == 150
    assert v["phases_first_delay_150_samples"] == 2
    assert v["recovery_edge_phases"] == 0
    assert v["relative_rate_0_5ms"] == 0.0


def test_measure_serve_angles_on_synthetic_output(tmp_path: Path) -> None:
    angles, runs = s09.measure_serve_angles(_synthetic_output(tmp_path), _SERVE_CFG, 2.0)
    assert list(angles.columns) == s09._BY_RALLY_COLUMNS
    assert len(angles) == 6 and angles["in_window"].all()
    assert angles["hits"].tolist() == [1, 0] * 3
    assert angles["theta_deg"].to_numpy() == pytest.approx(np.degrees(np.arctan(0.5 / 0.9)))
    assert runs["ball_impact_run"].tolist() == [1, 1, 1]


def test_run_writes_the_six_tables(tmp_path: Path) -> None:
    tables = s09.run(_synthetic_output(tmp_path), _synthetic_design())
    assert sorted(tables) == sorted(
        [
            "post_pulse_profile.csv",
            "post_pulse_by_phase.csv",
            "post_pulse_values.csv",
            "serve_angles_by_rally.csv",
            "serve_angles_rallies_30plus.csv",
            "serve_angles_values.csv",
        ]
    )
    serve = dict(zip(tables["serve_angles_values.csv"]["name"], tables["serve_angles_values.csv"]["value"], strict=True))
    assert serve["rallies_total"] == 6 and serve["qc_runs_equal_to_package"] == 3


def test_run_refuses_a_non_descriptive_role(tmp_path: Path) -> None:
    design = _synthetic_design()
    design["posthoc"]["role"] = "confirmatory"
    with pytest.raises(ValueError, match="descriptive_only"):
        s09.run(tmp_path, design)
