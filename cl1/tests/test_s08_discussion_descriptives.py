"""Unit tests of s08_discussion_descriptives, the descriptive values of
the campaign (`python cl1/s08_discussion_descriptives.py`), which reads
released tables and writes diagnostics/discussion_descriptives.csv and
diagnostics/two_electrode_event_share.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import cl1.s05_stats as s05_stats
import cl1.s08_discussion_descriptives as s08
from cl1.s08_discussion_descriptives import (
    _full_window_median_rows,
    _hodges_lehmann_point,
    _motor_control_group_rows,
    _motor_share_rows,
    _paired_hl_rows,
    _sign_count_rows,
    build_discussion_descriptives,
    campaign_order,
    main,
)


def test_hodges_lehmann_point_is_median_of_walsh_averages_not_raw_median() -> None:
    # d=[1,2,4]: Walsh averages (i<=j) sorted = [1, 1.5, 2, 2.5, 3, 4],
    # median = (2+2.5)/2 = 2.25. The raw median of d is 2, so this
    # distinguishes the two.
    assert _hodges_lehmann_point(np.array([1.0, 2.0, 4.0])) == pytest.approx(2.25)


def test_campaign_order_is_folder_utc_ascending() -> None:
    identity_df = pd.DataFrame({
        "measure_id": ["pong_003", "pong_001", "pong_002"],
        "folder_utc": ["2026-04-10_.." , "2026-03-28_..", "2026-04-01_.."],
    })
    order = campaign_order(identity_df)
    by_id = order.set_index("measure_id")["campaign_order"]
    assert by_id["pong_001"] == 1
    assert by_id["pong_002"] == 2
    assert by_id["pong_003"] == 3


def _window_diffs_fixture() -> pd.DataFrame:
    # 3 sessions x {G1,G2} x {ace_ratio, longest_rally}, T1/T2 raw values.
    rows = []
    data = {
        ("pong_001", "G1", "ace_ratio"): (0.10, 0.20),
        ("pong_001", "G2", "ace_ratio"): (0.05, 0.30),
        ("pong_002", "G1", "ace_ratio"): (0.20, 0.10),
        ("pong_002", "G2", "ace_ratio"): (0.25, 0.05),
        ("pong_003", "G1", "ace_ratio"): (0.15, 0.15),
        ("pong_003", "G2", "ace_ratio"): (0.15, 0.15),
        ("pong_001", "G1", "longest_rally"): (5.0, 8.0),
        ("pong_001", "G2", "longest_rally"): (6.0, 12.0),
        ("pong_002", "G1", "longest_rally"): (4.0, 4.0),
        ("pong_002", "G2", "longest_rally"): (9.0, 9.0),
        ("pong_003", "G1", "longest_rally"): (3.0, 3.0),
        ("pong_003", "G2", "longest_rally"): (3.0, 10.0),
    }
    polarity = {"ace_ratio": -1.0, "longest_rally": 1.0}
    for (measure_id, phase, metric), (t1, t2) in data.items():
        delta_raw = t2 - t1
        rows.append({
            "measure_id": measure_id, "phase": phase, "metric": metric,
            "T1": t1, "T2": t2, "delta_raw": delta_raw,
            "delta_polarity": polarity[metric] * delta_raw,
        })
    return pd.DataFrame(rows)


def test_sign_count_rows_counts_positive_negative_zero() -> None:
    window_diffs = _window_diffs_fixture()
    rows = {r["name"]: r for r in _sign_count_rows(window_diffs)}
    # ace_ratio polarity=-1: delta_polarity = -(T2-T1).
    # pong_001 G1: -(0.20-0.10) = -0.10 (negative)
    # pong_002 G1: -(0.10-0.20) = +0.10 (positive)
    # pong_003 G1: -(0.15-0.15) = 0.0 (zero)
    assert rows["sign_count_ace_ratio_G1_positive"]["value"] == 1
    assert rows["sign_count_ace_ratio_G1_negative"]["value"] == 1
    assert rows["sign_count_ace_ratio_G1_zero"]["value"] == 1
    assert rows["sign_count_ace_ratio_G1_positive"]["n"] == 3
    assert rows["sign_count_ace_ratio_G1_positive"]["source_file"] == "diagnostics/behaviour_window_differences.csv"


def test_paired_hl_rows_matches_hand_computed_pseudomedian_and_sign_counts() -> None:
    window_diffs = _window_diffs_fixture()
    rows = _paired_hl_rows(
        window_diffs, metric="longest_rally", phase_a="G1", which_a="T1", phase_b="G2", which_b="T1",
        label="longest_rally_G2T1_minus_G1T1",
    )
    by_name = {r["name"]: r for r in rows}
    # T1(G2) - T1(G1): pong_001: 6-5=1, pong_002: 9-4=5, pong_003: 3-3=0.
    d = np.array([1.0, 5.0, 0.0])
    assert by_name["hl_longest_rally_G2T1_minus_G1T1"]["value"] == pytest.approx(_hodges_lehmann_point(d))
    assert by_name["hl_longest_rally_G2T1_minus_G1T1_n_positive"]["value"] == 2
    assert by_name["hl_longest_rally_G2T1_minus_G1T1_n_negative"]["value"] == 0
    assert by_name["hl_longest_rally_G2T1_minus_G1T1"]["n"] == 3


def test_full_window_median_rows_only_uses_full_window() -> None:
    long_df = pd.DataFrame([
        {"measure_id": "pong_001", "phase": "G1", "metric": "hit_miss", "window": "full", "value": 0.5},
        {"measure_id": "pong_002", "phase": "G1", "metric": "hit_miss", "window": "full", "value": 0.9},
        {"measure_id": "pong_001", "phase": "G1", "metric": "hit_miss", "window": "T1", "value": 999.0},
    ])
    rows = {r["name"]: r for r in _full_window_median_rows(long_df, 2700.0)}
    assert rows["median_full_hit_miss_G1"]["value"] == pytest.approx(0.7)
    assert rows["median_full_hit_miss_G1"]["n"] == 2


def test_motor_share_rows_averages_the_three_phases() -> None:
    electrode_role_summary = pd.DataFrame([
        {"measure_id": "pong_001", "phase": "G1", "motor_share": 0.8},
        {"measure_id": "pong_001", "phase": "REST", "motor_share": 0.9},
        {"measure_id": "pong_001", "phase": "G2", "motor_share": 1.0},
    ])
    order = pd.DataFrame({"measure_id": ["pong_001"], "campaign_order": [1]})
    rows = _motor_share_rows(electrode_role_summary, order)
    assert len(rows) == 1
    assert rows[0]["name"] == "motor_share_pong_001"
    assert rows[0]["value"] == pytest.approx(0.9)
    assert rows[0]["n"] == 3


def test_motor_control_group_rows_slices_by_declared_campaign_ranges() -> None:
    # Toy campaign of 5 sessions, groups shrunk to fit: first 2, last 2,
    # middle 2-3. The row names follow the groups.
    cfg = {"motor_sessions": {"first": 2, "last": 2, "middle": [2, 3]}}

    order = pd.DataFrame({
        "measure_id": ["pong_001", "pong_002", "pong_003", "pong_004", "pong_005"],
        "campaign_order": [1, 2, 3, 4, 5],
    })
    rows_by_session = []
    # first (1,2): small |MBI|/immobile; middle (2,3): mixed; last (4,5): large |MBI|/immobile.
    specs = {
        "pong_001": {"MBI_command": 0.1, "immobile_max_run_s": 1.0, "endstop_fraction": 0.2},
        "pong_002": {"MBI_command": -0.2, "immobile_max_run_s": 2.0, "endstop_fraction": 0.3},
        "pong_003": {"MBI_command": 0.3, "immobile_max_run_s": 3.0, "endstop_fraction": 0.9},
        "pong_004": {"MBI_command": 0.9, "immobile_max_run_s": 50.0, "endstop_fraction": 0.5},
        "pong_005": {"MBI_command": -0.95, "immobile_max_run_s": 60.0, "endstop_fraction": 0.6},
    }
    for measure_id, spec in specs.items():
        for phase in ("G1", "REST", "G2"):
            rows_by_session.append({"measure_id": measure_id, "phase": phase, **spec})
    motor_control = pd.DataFrame(rows_by_session)

    rows = {r["name"]: r for r in _motor_control_group_rows(motor_control, order, cfg)}
    assert rows["median_abs_mbi_command_first2"]["value"] == pytest.approx(np.median([0.1, 0.1, 0.1, 0.2, 0.2, 0.2]))
    assert rows["median_abs_mbi_command_last2"]["value"] == pytest.approx(np.median([0.9] * 3 + [0.95] * 3))
    assert rows["min_abs_mbi_command_2_3"]["value"] == pytest.approx(0.2)  # min(|0.2|, |0.3|) across pong_002/003
    assert rows["max_immobile_max_run_s_first2"]["value"] == pytest.approx(2.0)
    # Both last sessions (pong_004, pong_005) have all 3 phases > 2.0.
    assert rows["n_sessions_last2_all_phases_exceed_first2_max"]["value"] == 2
    assert rows["max_immobile_max_run_s_last2"]["value"] == pytest.approx(60.0)
    assert rows["min_endstop_fraction_2_3"]["value"] == pytest.approx(0.3)
    assert rows["max_endstop_fraction_2_3"]["value"] == pytest.approx(0.9)
    assert rows["median_abs_mbi_command_last2"]["definition"].endswith("campaign sessions 4-5.")


def test_motor_control_group_rows_stops_on_an_na_immobile_max_run() -> None:
    """n_sessions_last*_all_phases_exceed_first*_max compares the three
    phases of each session: an NA phase stops the run instead of the
    minimum being taken over two phases."""
    order = pd.DataFrame({"measure_id": [f"pong_{i:03d}" for i in range(1, 27)], "campaign_order": range(1, 27)})
    motor_control = pd.DataFrame([
        {"measure_id": mid, "phase": phase, "MBI_command": 0.1, "endstop_fraction": 0.2,
         "immobile_max_run_s": float("nan") if (mid == "pong_026" and phase == "REST") else 1.0}
        for mid in order["measure_id"] for phase in ("G1", "REST", "G2")
    ])
    with pytest.raises(ValueError, match="NA immobile_max_run_s"):
        _motor_control_group_rows(motor_control, order, _DISCUSSION)


def test_motor_control_group_rows_stops_on_a_missing_phase() -> None:
    """A session with no REST row stops the run: its minimum is never
    taken over the two phases left."""
    order = pd.DataFrame({"measure_id": [f"pong_{i:03d}" for i in range(1, 27)], "campaign_order": range(1, 27)})
    motor_control = pd.DataFrame([
        {"measure_id": mid, "phase": phase, "MBI_command": 0.1, "endstop_fraction": 0.2,
         "immobile_max_run_s": 2.0 if i > 19 else 1.0}
        for i, mid in enumerate(order["measure_id"], start=1) for phase in ("G1", "REST", "G2")
        if not (mid == "pong_026" and phase == "REST")
    ])
    with pytest.raises(ValueError, match="lacks or repeats a phase for \\['pong_026'\\]"):
        _motor_control_group_rows(motor_control, order, _DISCUSSION)


def test_motor_share_rows_stops_on_a_session_missing_from_order() -> None:
    electrode_role_summary = pd.DataFrame([{"measure_id": "pong_002", "phase": "G1", "motor_share": 0.8}])
    order = pd.DataFrame({"measure_id": ["pong_001"], "campaign_order": [1]})
    with pytest.raises(KeyError, match="pong_002"):
        _motor_share_rows(electrode_role_summary, order)


def test_motor_control_group_rows_raises_on_session_missing_from_order() -> None:
    order = pd.DataFrame({"measure_id": ["pong_001"], "campaign_order": [1]})
    motor_control = pd.DataFrame([
        {"measure_id": "pong_001", "phase": "G1", "MBI_command": 0.1, "immobile_max_run_s": 1.0, "endstop_fraction": 0.2},
        {"measure_id": "pong_999", "phase": "G1", "MBI_command": 0.1, "immobile_max_run_s": 1.0, "endstop_fraction": 0.2},
    ])
    with pytest.raises(ValueError, match="pong_999"):
        _motor_control_group_rows(motor_control, order, _DISCUSSION)


def test_build_discussion_descriptives_has_the_declared_columns() -> None:
    window_diffs = _window_diffs_fixture()
    motor_control = pd.DataFrame([
        {
            "measure_id": mid, "folder_utc": f"2026-0{i+3}-01_00-00-00.000+00-00", "phase": phase,
            "MBI_command": 0.1 * i, "immobile_max_run_s": float(i), "endstop_fraction": 0.1 * i,
        }
        for i, mid in enumerate(("pong_001", "pong_002", "pong_003"))
        for phase in ("G1", "REST", "G2")
    ])
    electrode_role_summary = pd.DataFrame([
        {"measure_id": mid, "phase": phase, "motor_share": 0.5}
        for mid in ("pong_001", "pong_002", "pong_003")
        for phase in ("G1", "REST", "G2")
    ])
    long_df = pd.DataFrame([
        {"measure_id": mid, "phase": phase, "metric": metric, "window": "full", "value": 1.0}
        for mid in ("pong_001", "pong_002", "pong_003")
        for phase in ("G1", "REST", "G2")
        for metric in ("ace_ratio", "hit_miss", "longest_rally")
    ])

    result = build_discussion_descriptives(
        window_diffs, motor_control, electrode_role_summary, long_df, _DISCUSSION, window_s=2700.0
    )
    assert list(result.columns) == ["name", "value", "n", "source_file", "definition"]
    assert result["name"].is_unique
    assert len(result) > 0


_DESIGN = yaml.safe_load((Path(s08.__file__).parent / "design.yaml").read_text(encoding="utf-8"))
_MEASURING = list(_DESIGN["neural"]["channels"]["measuring_ids"])
_FEEDBACK = list(_DESIGN["neural"]["channels"]["feedback_ids"])
_DISCUSSION = _DESIGN["discussion"]
_SENSORY = list(range(8, 16))
_MOTOR_UP = [50, 51, 54, 55, 58, 59, 62]
_MOTOR_DOWN = [48, 49, 52, 53, 57, 60, 61]
_PHASES = ("G1", "REST", "G2")


def _session(k: int) -> tuple[str, str]:
    """measure_id and folder_utc of campaign session k (1-indexed)."""
    return f"pong_{k:03d}", f"2026-04-{k:02d}_10-00-00.000+00-00"


def _order(n: int = 26) -> pd.DataFrame:
    return pd.DataFrame({"measure_id": [_session(k)[0] for k in range(1, n + 1)], "campaign_order": range(1, n + 1)})


# shared helpers


def test_hodges_lehmann_matches_s05_on_the_same_vectors() -> None:
    for d in (np.array([1.0, 2.0, 4.0]), np.random.default_rng(3).normal(size=26)):
        assert np.array_equal(s08._walsh_averages(d), s05_stats._walsh_averages(d))
        assert _hodges_lehmann_point(d) == float(np.median(s05_stats._walsh_averages(d)))


def test_values_frame_keeps_counts_as_integers(tmp_path: Path) -> None:
    frame = s08.values_frame([s08._row("count", np.int64(2309), 52, "a", "b"), s08._row("x", 0.0, 1, "a", "b")])
    path = tmp_path / "v.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    text = path.read_text()
    assert "count,2309,52" in text and "x,0.0,1" in text


def test_values_frame_refuses_duplicates_and_booleans() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        s08.values_frame([s08._row("a", 1, 1, "s", "d"), s08._row("a", 2, 1, "s", "d")])
    with pytest.raises(TypeError):
        s08.values_frame([s08._row("a", True, 1, "s", "d")])


# per-family functions


def _full_long(values: dict[str, dict[str, list[float]]]) -> pd.DataFrame:
    rows = []
    for metric, by_phase in values.items():
        for phase, vals in by_phase.items():
            for k, v in enumerate(vals, start=1):
                rows.append({"measure_id": _session(k)[0], "phase": phase, "metric": metric, "window": "full", "value": v})
    return pd.DataFrame(rows)


def test_fano_median_rows() -> None:
    full = _full_long({"fano": {"G1": [1.0, 3.0, 5.0], "REST": [2.0, 2.0, 8.0], "G2": [1.0, 2.0, np.nan]}})
    v = {r["name"]: (r["value"], r["n"]) for r in s08.fano_median_rows(full)}
    assert v == {"median_full_fano_1s_G1": (3.0, 3), "median_full_fano_1s_REST": (2.0, 3), "median_full_fano_1s_G2": (1.5, 2)}


def test_mobile_fraction_rows() -> None:
    (row,) = s08.mobile_fraction_rows(pd.DataFrame({"immobile_fraction": [0.9, 0.99, 0.5]}))
    assert row["value"] == pytest.approx(0.1) and row["n"] == 3


def test_longest_rally_page_contribution_is_rank_g2_minus_rank_rest() -> None:
    full = _full_long({"longest_rally": {"REST": [1.0, 5.0, 2.0], "G1": [2.0, 5.0, 2.0], "G2": [3.0, 1.0, 2.0]}})
    lr = s08.longest_rally_by_phase(full, _order(3))
    assert lr["page_contribution"].tolist() == [2.0, -1.5, 0.0]
    assert lr["session"].tolist() == [1, 2, 3]


def test_longest_rally_without_campaign_order_raises() -> None:
    full = _full_long({"longest_rally": {"REST": [1.0], "G1": [2.0], "G2": [3.0]}})
    with pytest.raises(ValueError, match="campaign order"):
        s08.longest_rally_by_phase(full, _order(0))


def test_page_rows() -> None:
    n = 26
    full = _full_long({"longest_rally": {"REST": [1.0] * n, "G1": [2.0] * n, "G2": [3.0] * n}})
    lr = s08.longest_rally_by_phase(full, _order(n))
    v = {r["name"]: r["value"] for r in s08.page_rows(lr, _DISCUSSION)}
    assert v["page_longest_rally_contribution_first8"] == 16.0
    assert v["page_longest_rally_L"] == 12 * 26 + 2 * 26
    assert v["ordering_rest_le_g1_le_g2_sessions"] == 26 and v["ordering_rest_le_g1_le_g2_among_first13"] == 13


def test_long_g2_rally_rows() -> None:
    motor = pd.DataFrame(
        [
            {"measure_id": _session(k)[0], "phase": "G2", "immobile_fraction": k / 100, "immobile_max_run_s": float(k),
             "endstop_fraction": k / 50, "ball_impact_run": k % 4}
            for k in range(1, 27)
        ]
    )
    v = {r["name"]: r["value"] for r in s08.long_g2_rally_rows(motor, _order(), _DISCUSSION)}
    assert v["g2_long_rally_late_20_21_23_immobile_max_run_s_min"] == 20.0
    assert v["g2_long_rally_late_20_21_23_immobile_max_run_s_max"] == 23.0
    assert v["g2_long_rally_early_1_2_6_7_8_ball_impact_run_max"] == 3
    assert isinstance(v["g2_long_rally_early_1_2_6_7_8_ball_impact_run_max"], int)


def _roles(n_sessions: int = 26) -> pd.DataFrame:
    """electrode_role_rates.csv: every measuring channel of every phase."""
    rows = []
    for k in range(1, n_sessions + 1):
        mid, folder = _session(k)
        for phase in _PHASES:
            counts = {c: 1 for c in _MEASURING}
            top = (54, 61) if k <= 8 else (21, 62) if k <= 19 else (8, 21)
            counts[top[0]], counts[top[1]] = 100 + k, 50
            counts[17] = 30 if k <= 4 else 2
            total = sum(counts.values())
            for c in _MEASURING:
                role = "sensory" if c in _SENSORY else "motor_up" if c in _MOTOR_UP else "motor_down" if c in _MOTOR_DOWN else "unassigned"
                rows.append(
                    {"folder_utc": folder, "measure_id": mid, "phase": phase, "channel": c, "role": role,
                     "n_events": counts[c], "rate_hz": counts[c] / 2700.0, "share_of_phase_total": counts[c] / total}
                )
    return pd.DataFrame(rows)


def test_rest_share_rows() -> None:
    rows = s08.rest_share_rows(_roles(2), _DISCUSSION)
    v = {r["name"]: r["value"] for r in rows}
    assert len(rows) == 4
    assert v["rest_share_ch54_61_pong_001"] == pytest.approx(151 / 237)


def test_two_electrode_event_share_breaks_ties_on_the_lower_channel() -> None:
    roles = _roles(1)
    roles.loc[roles["channel"] == 17, "n_events"] = 50  # ties with channel 61
    table = s08.two_electrode_event_share(roles, _MEASURING)
    assert table.loc[table["phase"] == "G1", "electrodes"].item() == "54;17"
    assert table["event_share"].iloc[0] == pytest.approx(151 / roles[(roles.phase == "G1")]["n_events"].sum())


def test_two_electrode_event_share_needs_every_measuring_channel() -> None:
    roles = _roles(1)
    with pytest.raises(ValueError, match="measuring channels"):
        s08.two_electrode_event_share(roles[roles["channel"] != 1], _MEASURING)


def test_two_electrode_rows() -> None:
    roles = _roles()
    table = s08.two_electrode_event_share(roles, _MEASURING)
    v = {r["name"]: (r["value"], r["n"]) for r in s08.two_electrode_rows(table, roles, _order(), _DISCUSSION)}
    assert v["two_electrode_top_pair_sessions1to8"] == ("54+61", 24)
    assert v["two_electrode_top_pair_sessions9to19_phases"] == (33, 33)
    assert v["two_electrode_top_pair_sessions20to26"] == ("8+21", 21)
    assert v["share_ch8_21_median_sessions20to26_REST"][1] == 7


def test_feedback_rate_rows() -> None:
    v = {
        r["name"]: r["value"]
        for r in s08.feedback_rate_rows(_roles(), _order(), _DISCUSSION, feedback_ids=_FEEDBACK, measuring_ids=_MEASURING)
    }
    assert v["feedback_rate_hz_ch21_sessions23to26"] == pytest.approx(50 / 2700.0)
    assert v["feedback_others_max_rate_channel_sessions1to4"] == 17
    assert v["feedback_others_max_rate_hz_sessions1to4"] == pytest.approx(30 / 2700.0)


def test_feedback_rate_rows_refuse_a_set_without_a_sensory_electrode_or_with_a_motor_one() -> None:
    for ids in ([c for c in _FEEDBACK if c != 9], [*_FEEDBACK, 48]):
        with pytest.raises(ValueError, match="feedback_ids"):
            s08.feedback_rate_rows(_roles(1), _order(1), _DISCUSSION, feedback_ids=ids, measuring_ids=_MEASURING)


def _ticks(spans: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for key, (a, b) in spans.items():
        mid, phase = key.split("/")
        rows += [{"folder_utc": "f", "measure_id": mid, "phase": phase, "timestamp_s": t} for t in (a, (a + b) / 2, b)]
    return pd.DataFrame(rows)


def test_phase_spans_and_exact_end_rows(tmp_path: Path) -> None:
    out = tmp_path
    _ticks({"pong_001/G1": (10.0, 2710.0), "pong_001/REST": (20.0, 2760.0), "pong_002/G2": (0.0, 2700.04)}).to_parquet(
        out / "ticks.parquet", row_group_size=4
    )
    spans = s08.phase_spans(out)
    assert spans["t_first"].tolist() == [10.0, 20.0, 0.0]
    exact, shortest = s08.exact_end_rows(spans, 2700.0, _DISCUSSION)
    assert exact["value"] == 2 and exact["definition"].endswith("pong_001 G1;pong_002 G2")
    assert shortest["value"] == pytest.approx(2700.0)


def test_seconds_since_last_miss() -> None:
    since = s08.seconds_since_last_miss(np.array([0.5, 1.5, 6.0]), np.array([1.0, 5.0]))
    assert np.isinf(since[0]) and since[1:].tolist() == pytest.approx([0.5, 1.0])
    assert np.isinf(s08.seconds_since_last_miss(np.array([1.0]), np.array([]))).all()


def test_inter_event_intervals_are_counted_in_samples() -> None:
    events = pd.DataFrame(
        {"folder_utc": "f", "phase": "G1", "channel": [17, 17, 17, 3],
         "timestamp_s": [1.0, 1.0038, 1.00760004, 2.0]}
    )
    ieis = s08.inter_event_intervals(events)
    assert ieis["iei_samples"].tolist() == [95, 95]


def test_band_samples_keeps_the_bounds_on_the_sample_grid() -> None:
    """2.1 ms is 52.5 samples at 25 kHz and 3.8 ms is 95. In floating point
    2.2 * 25 is just above 55 and 2.28 * 25 just below 57: the exact
    product keeps both on the grid."""
    assert s08.band_samples([2.1, 3.8]) == (53, 95)
    assert s08.band_samples([2.2, 2.28]) == (55, 57)


def test_check_session_numbers_stops_on_a_group_beyond_the_campaign() -> None:
    s08.check_session_numbers(_DISCUSSION, 26)
    with pytest.raises(ValueError, match=r"sessions outside 1-25: \[26\]"):
        s08.check_session_numbers(_DISCUSSION, 25)
    inverted = {**_DISCUSSION, "page_groups": {**_DISCUSSION["page_groups"], "last7": [26, 20]}}
    with pytest.raises(ValueError, match=r"ranges with a > b: \[\[26, 20\]\]"):
        s08.check_session_numbers(inverted, 26)
    groups = {"page_groups": {}, "long_g2_rally_sessions": {}, "pair_groups": {}, "feedback_periods": {}}
    small = {"motor_sessions": {"first": 1, "last": 3, "middle": [1, 2]}, "ordering_first_sessions": 1, **groups}
    with pytest.raises(ValueError, match="motor_sessions.last: 3"):
        s08.check_session_numbers(small, 2)


def test_short_iei_rows() -> None:
    def ev(phase: str, channel: int, times: list[float]) -> pd.DataFrame:
        return pd.DataFrame({"folder_utc": "f", "phase": phase, "channel": channel, "timestamp_s": times})

    events = pd.concat(
        [
            ev("REST", 3, [0.0, 0.00388, 1.0]),  # shortest Rest IEI: 97 samples
            ev("G1", 17, [10.0, 10.0020, 10.0058, 20.0]),  # 50 (too short), 95 (in), then a long one
            ev("G1", 5, [11.0, 11.00212]),  # 53 samples: in
            ev("G2", 17, [30.0, 30.00384]),  # 96 samples: below the Rest minimum only
        ]
    )
    game_phases = pd.MultiIndex.from_tuples([("f", "G1"), ("f", "G2")], names=["folder_utc", "phase"])
    misses = {("f", "G1"): np.array([1.0])}
    v = {
        r["name"]: (r["value"], r["n"])
        for r in s08.short_iei_rows(events, game_phases, misses, _DISCUSSION, scope="s", suffix="", with_below_rest=True)
    }
    assert v["rest_min_iei_samples"] == (97, 2)
    assert v["game_short_iei_2p1_3p8ms_n"] == (2, 5)
    assert v["game_short_iei_2p1_3p8ms_fraction_of_all_ieis"] == (pytest.approx(2 / 7), 7)
    assert v["game_short_iei_2p1_3p8ms_per_phase_min"] == (0, 2)
    assert v["game_short_iei_2p1_3p8ms_phases_present"] == (1, 2)
    assert v["game_short_iei_2p1_3p8ms_share_channel_17"] == (0.5, 2)
    assert v["game_short_iei_2p1_3p8ms_share_within_4s_after_miss"] == (0.0, 2)
    assert v["game_iei_below_rest_min_n"] == (4, 5)
    whole = s08.short_iei_rows(events, game_phases, misses, _DISCUSSION, scope="s", suffix="_whole_phase", with_below_rest=False)
    assert all(r["name"].endswith("_whole_phase") for r in whole)
    assert not any("below_rest" in r["name"] for r in whole)


# whole stage


def _synthetic_output(tmp_path: Path) -> Path:
    """A 26-session output folder with every table s08 reads."""
    out = tmp_path / "output"
    diagnostics = out / "diagnostics"
    diagnostics.mkdir(parents=True)
    motor, summary, long_rows, diffs, ticks, events, game = [], [], [], [], [], [], []
    for k in range(1, 27):
        mid, folder = _session(k)
        for p, phase in enumerate(_PHASES):
            t0 = 10_000.0 * k + 3000.0 * p
            motor.append(
                {"folder_utc": folder, "measure_id": mid, "phase": phase, "MBI_command": 0.1, "immobile_max_run_s": float(k),
                 "endstop_fraction": 0.5, "immobile_fraction": 0.97, "ball_impact_run": 2}
            )
            summary.append({"measure_id": mid, "phase": phase, "motor_share": 0.2})
            for metric, value in (("ace_ratio", 0.2), ("hit_miss", 1.0), ("longest_rally", float(p + 1)), ("fano", 4.0)):
                long_rows.append({"folder_utc": folder, "measure_id": mid, "phase": phase, "window": "full", "metric": metric, "value": value})
            for window in ("T1", "T2"):
                for metric in ("ace_ratio", "longest_rally"):
                    long_rows.append({"folder_utc": folder, "measure_id": mid, "phase": phase, "window": window, "metric": metric, "value": 0.1})
                    diffs.append({"measure_id": mid, "phase": phase, "metric": metric, "T1": 0.1, "T2": 0.2, "delta_polarity": 0.1})
            for metric in ("hit_miss",):
                diffs.append({"measure_id": mid, "phase": phase, "metric": metric, "T1": 0.1, "T2": 0.2, "delta_polarity": 0.1})
            ticks += [{"folder_utc": folder, "measure_id": mid, "phase": phase, "timestamp_s": t} for t in (t0, t0 + 2700.0)]
            times = t0 + np.array([1.0, 1.0038, 2.0, 2700.5])
            events.append(pd.DataFrame({"folder_utc": folder, "measure_id": mid, "phase": phase, "timestamp_s": times, "channel": 17}))
            events.append(pd.DataFrame({"folder_utc": folder, "measure_id": mid, "phase": phase, "timestamp_s": t0 + np.array([5.0, 5.01]), "channel": 3}))
            game.append({"folder_utc": folder, "phase": phase, "timestamp_s": t0 + 0.5, "kind": "MISS"})
    pd.DataFrame(motor).to_csv(diagnostics / "motor_control.csv", index=False)
    pd.DataFrame(summary).to_csv(diagnostics / "electrode_role_summary.csv", index=False)
    pd.DataFrame(diffs).to_csv(diagnostics / "behaviour_window_differences.csv", index=False)
    roles = _roles()
    roles["folder_utc"] = roles["measure_id"].map(lambda m: _session(int(m[-3:]))[1])
    roles.to_csv(diagnostics / "electrode_role_rates.csv", index=False)
    pd.DataFrame(long_rows).to_csv(out / "long.csv", index=False)
    pd.DataFrame(ticks).to_parquet(out / "ticks.parquet")
    pd.concat(events).to_parquet(out / "events.parquet")
    pd.DataFrame(game).to_parquet(out / "game_events.parquet")
    return out


def test_run_on_synthetic_output(tmp_path: Path) -> None:
    result, two_electrodes = s08.run(_synthetic_output(tmp_path), _DESIGN)
    assert list(result.columns) == ["name", "value", "n", "source_file", "definition"]
    assert result["name"].is_unique
    v = dict(zip(result["name"], result["value"], strict=True))
    assert v["median_full_fano_1s_G1"] == 4.0
    assert v["phases_ending_exactly_2700s"] == 78
    assert v["game_short_iei_2p1_3p8ms_n"] == 52
    assert v["game_short_iei_2p1_3p8ms_n_whole_phase"] == 52
    assert v["game_short_iei_2p1_3p8ms_share_within_4s_after_miss"] == 1.0
    assert len(two_electrodes) == 78


def test_main_writes_only_its_own_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    out = _synthetic_output(tmp_path)
    code = hashlib.sha256()
    for path in sorted(Path(s08.__file__).resolve().parent.glob("s0[1-9]_*.py")):
        code.update(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    config = hashlib.sha256(s08._DEFAULT_DESIGN_YAML_PATH.read_bytes()).hexdigest()
    pd.DataFrame({"analysis_code_hash": [code.hexdigest()], "config_sha256": [config]}).to_parquet(out / "manifest.parquet")
    monkeypatch.setattr(s08, "_DEFAULT_OUTPUT_DIR", out)
    monkeypatch.setattr(s08, "_DEFAULT_DIAGNOSTICS_DIR", out / "diagnostics")
    before = {p.name for p in out.rglob("*")}

    main()

    after = {p.name for p in out.rglob("*")}
    assert after - before == {"discussion_descriptives.csv", "two_electrode_event_share.csv"}
    assert b"\r" not in (out / "diagnostics" / "discussion_descriptives.csv").read_bytes()


def test_main_refuses_a_manifest_from_another_code_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _synthetic_output(tmp_path)
    pd.DataFrame({"analysis_code_hash": ["stale"], "config_sha256": ["stale"]}).to_parquet(out / "manifest.parquet")
    monkeypatch.setattr(s08, "_DEFAULT_OUTPUT_DIR", out)
    with pytest.raises(RuntimeError, match="different code tree"):
        main()


def test_ordering_counts_ties_as_ordered() -> None:
    """Rest <= G1 <= G2 holds with ties: equal values are in order."""
    full = _full_long({"longest_rally": {"REST": [1.0, 2.0, 2.0], "G1": [1.0, 2.0, 3.0], "G2": [1.0, 3.0, 2.0]}})
    v = {r["name"]: r["value"] for r in s08.page_rows(s08.longest_rally_by_phase(full, _order(3)), _DISCUSSION)}
    assert v["ordering_rest_le_g1_le_g2_sessions"] == 2
