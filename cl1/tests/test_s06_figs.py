"""Unit tests of s06_figs. Each fig_* function is built from small
synthetic tables with the columns of long.csv, rally_durations.csv,
results.csv and the diagnostics tables; the six figures are exactly those
`main()` writes; and the shared rules hold: no unbounded interval drawn as
a point, the primary session set taken from the QC resolution and no
p-value printed.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from cl1.s05_stats import behaviour_window_differences
from cl1.s06_figs import (
    _JOURNAL_FONT,
    QCResolutionError,
    _load_qc_resolution,
    _motor_electrode_count,
    _primary_sessions,
    _session_day_group_root,
    _valid_branching_folders,
    fig_behavioural_contrasts,
    fig_campaign_and_qc,
    fig_event_stream_contrasts,
    fig_mr_diagnostics,
    fig_rally_temporal_positions,
    fig_stereotypy_and_motor,
)

_FOLDERS = [f"2026-03-{28 + i:02d}_00-00-00.000+00-00" for i in range(4)]
_METRICS = ("hit_miss", "longest_rally", "ace_ratio")
_POLARITY = {"hit_miss": 1.0, "longest_rally": 1.0, "ace_ratio": -1.0}
_ANALYSIS_WINDOW_S = 2700.0
_OUTLIER_FOLDER = _FOLDERS[1]  # "pong_013" in the fixtures below
_MEASURE_ID_BY_FOLDER = {f: ("pong_013" if f == _OUTLIER_FOLDER else f"pong_{i:03d}") for i, f in enumerate(_FOLDERS)}
_SESSION_ORDER_BY_FOLDER = {f: i for i, f in enumerate(_FOLDERS)}
_SESSION_ORDER_BY_MEASURE_ID = {_MEASURE_ID_BY_FOLDER[f]: i for f, i in _SESSION_ORDER_BY_FOLDER.items()}


@pytest.fixture(autouse=True)
def _close_figures_after_each_test():
    """This module builds one or more Figures per test and never closes
    them. matplotlib's pyplot interface retains every one until closed,
    which would otherwise leak memory across the suite."""
    yield
    plt.close("all")


def _all_texts(fig) -> str:
    titles = " ".join(
        (ax.get_title(loc=loc) or "") for ax in fig.axes for loc in ("left", "center", "right")
    )
    return " ".join(t.get_text() for ax in fig.axes for t in ax.texts) + " " + titles + " " + " ".join(
        (ax.get_xlabel() or "") + " " + (ax.get_ylabel() or "") for ax in fig.axes
    ) + " " + " ".join(t.get_text() for t in fig.texts)


def _make_resolution(excluded_from_primary: list[str] | None = None) -> dict:
    return {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": excluded_from_primary or [],
        "sensitivities": [{"name": "sens_excl_pong013", "excluded_measure_ids": ["pong_013"]}],
    }


def _make_session_qc() -> pd.DataFrame:
    return pd.DataFrame({
        "folder_utc": _FOLDERS,
        "session_order": range(len(_FOLDERS)),
        "max_same_position_run_session": [2, 21, 3, 2],
    })


def _make_manifest() -> pd.DataFrame:
    rows = []
    for i, folder in enumerate(_FOLDERS):
        for phase in ("G1", "REST", "G2"):
            rows.append({
                "folder_utc": folder, "measure_id": _MEASURE_ID_BY_FOLDER[folder],
                "phase": phase, "session_order": i,
                "phase_duration_s": 2700.0 + (50.0 if folder == _OUTLIER_FOLDER else 5.0),
                "tail_s": 50.0 if folder == _OUTLIER_FOLDER else 5.0,
            })
    return pd.DataFrame(rows)


def _make_long_full(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for folder in _FOLDERS:
        for phase in ("G1", "REST", "G2"):
            for metric in _METRICS + ("event_rate", "fano", "branching_m", "burst_rate", "burst_participation"):
                extra = {"n_eligible": int(rng.integers(3, 15))} if metric in ("burst_rate", "burst_participation") else {}
                rows.append({"folder_utc": folder, "phase": phase, "metric": metric,
                             "window": "full", "value": float(rng.uniform(0.5, 2.0)), **extra})
    return pd.DataFrame(rows)


def _make_long_df(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for folder in _FOLDERS:
        for phase in ("G1", "REST", "G2"):
            for metric in _METRICS:
                for window in ("T1", "T2", "full"):
                    rows.append({"folder_utc": folder, "phase": phase, "metric": metric,
                                 "window": window, "value": float(rng.uniform(0.5, 2.0))})
    return pd.DataFrame(rows)


def _make_window_diffs(long_df: pd.DataFrame) -> pd.DataFrame:
    """diagnostics/behaviour_window_differences.csv,
    built with s05's own function so the fixture can never drift from
    what s06 reads."""
    return behaviour_window_differences(long_df, _make_manifest(), _FOLDERS, list(_METRICS), _POLARITY)


def _make_rally_durations(rng: np.random.Generator) -> pd.DataFrame:
    # t_start_rel_s in [0, 2700): s02_behaviour does not write a rally
    # that starts in the tail (t_start_rel_s >= analysis_window_s), so a
    # realistic rally_durations.csv has no value outside the domain.
    rows = []
    for folder in _FOLDERS:
        for phase in ("G1", "REST", "G2"):
            t_starts = np.sort(rng.uniform(0, 2699.9, 20))
            for t in t_starts:
                rows.append({
                    "folder_utc": folder, "phase": phase,
                    "length": int(rng.integers(0, 20)),
                    "duration_s": float(rng.uniform(0, 60)),
                    "t_start_rel_s": float(t),
                })
    return pd.DataFrame(rows)


def _make_attempt_ledger() -> pd.DataFrame:
    # Shaped like diagnostics/attempt_ledger.csv: session_day_utc/session_day_outcome/
    # relaunch_of drive the panel-a timeline at day grain, plus
    # launch-level relaunch and recording-error marks.
    rows = [
        {
            "folder_utc": f, "session_day_utc": f[:10], "session_day_outcome": "completed",
            "termination_cause": "completed_analysed", "relaunch_of": None,
        }
        for f in _FOLDERS
    ]
    rows.append({
        # A same-day relaunch mark on an otherwise-completed day.
        "folder_utc": "2026-03-29_01-00-00.000+00-00", "session_day_utc": "2026-03-29",
        "session_day_outcome": "completed", "termination_cause": "run_time_limit_G2_incomplete",
        "relaunch_of": "2026-03-29_00-00-00.000+00-00",
    })
    rows.append({
        # A day with no completed launch at all.
        "folder_utc": "2026-04-15_00-00-00.000+00-00", "session_day_utc": "2026-04-15",
        "session_day_outcome": "not_completed", "termination_cause": "recording_error_end_G1",
        "relaunch_of": None,
    })
    rows.append({
        # The same calendar date as _FOLDERS[2]
        # (2026-03-30, already completed) but a different session-day:
        # the earlier launch that date already completed, so this one
        # opens its own new group (relaunch_of stays null) rather than
        # being read as its relaunch. Mirrors the real 2026-05-04 case
        # (pong_026 completed at 00:28, the 17:59 launch is a distinct,
        # non-completed 30th session-day).
        "folder_utc": "2026-03-30_18-00-00.000+00-00", "session_day_utc": "2026-03-30",
        "session_day_outcome": "not_completed", "termination_cause": "run_time_limit_G2_incomplete",
        "relaunch_of": None,
    })
    return pd.DataFrame(rows)


_N_LAUNCHES = len(_make_attempt_ledger())  # registry_all.csv rows: the same campaign launches


def _make_results_df() -> pd.DataFrame:
    rows = []
    intrarun_rows = [
        ("hit_miss", "G1", 0.1, -0.1, 0.3, 4), ("hit_miss", "G2", 0.1, -0.1, 0.3, 4),
        ("hit_miss", "REST", 0.0, -0.2, 0.2, 4),
        ("longest_rally", "G1", 1.0, -1.0, 3.0, 4), ("longest_rally", "G2", 1.0, -1.0, 3.0, 4),
        ("longest_rally", "REST", 0.0, -2.0, 2.0, 4),
        ("ace_ratio", "G1", -0.05, -0.15, 0.05, 4), ("ace_ratio", "G2", -0.05, -0.15, 0.05, 4),
        ("ace_ratio", "REST", 0.0, -0.1, 0.1, 4),
    ]
    for metric, contrast, hl, lo, hi, n in intrarun_rows:
        rows.append({
            "analysis_id": f"intrarun:{metric}:{contrast}", "analysis_set": "primary",
            "family": "intrarun", "metric": metric, "contrast": contrast, "window": "T2-T1",
            "n_expected": 4, "n_used": n, "n_flagged_excluded": 0, "n_na_reasons": None,
            "sensitivity_vacuous": False, "statistic_name": "pratt_signed_rank_Tplus",
            "statistic_value": 5.0, "estimate_HL": hl, "ci95_lo": lo, "ci95_hi": hi,
            "alternative": "two-sided", "polarity": 1.0, "mask_applied": False,
            "observable_fraction": 1.0, "p_raw": 0.2,
        })
    for metric in _METRICS:
        rows.append({
            "analysis_id": f"did:{metric}:0.5*(dG1+dG2)-dREST", "analysis_set": "primary",
            "family": "did", "metric": metric, "contrast": "0.5*(dG1+dG2)-dREST", "window": "T2-T1",
            "n_expected": 4, "n_used": 4, "n_flagged_excluded": 0, "n_na_reasons": None,
            "sensitivity_vacuous": False, "statistic_name": "pratt_signed_rank_Tplus",
            "statistic_value": 3.0, "estimate_HL": 0.05, "ci95_lo": -0.05, "ci95_hi": 0.15,
            "alternative": "two-sided", "polarity": 1.0, "mask_applied": False,
            "observable_fraction": 1.0, "p_raw": 0.3,
        })
    # sens_excl_pong013 (the declared sensitivity without pong_013): values
    # deliberately far from the "primary" did rows above, so that the two
    # sets land at different positions in panel j.
    for metric in _METRICS:
        rows.append({
            "analysis_id": f"did:{metric}:0.5*(dG1+dG2)-dREST", "analysis_set": "sens_excl_pong013",
            "family": "did", "metric": metric, "contrast": "0.5*(dG1+dG2)-dREST", "window": "T2-T1",
            "n_expected": 3, "n_used": 3, "n_flagged_excluded": 1, "n_na_reasons": None,
            "sensitivity_vacuous": False, "statistic_name": "pratt_signed_rank_Tplus",
            "statistic_value": 2.0, "estimate_HL": 0.45, "ci95_lo": 0.20, "ci95_hi": 0.70,
            "alternative": "two-sided", "polarity": 1.0, "mask_applied": False,
            "observable_fraction": 1.0, "p_raw": 0.1,
        })
    # neural: one normal estimate, two NA-with-reason, one unbounded CI
    neural_rows = [
        ("fano", 0.24, -0.05, 0.5, 26, None),
        ("burst_rate", None, None, None, 0, "IBeIth_not_estimable=2;n_eligible_lt_spatial_min=24"),
        ("burst_participation", None, None, None, 0, "IBeIth_not_estimable=2;n_eligible_lt_spatial_min=24"),
        ("branching_m", 0.0, float("-inf"), float("inf"), 5, None),
    ]
    for metric, hl, lo, hi, n, reason in neural_rows:
        rows.append({
            "analysis_id": f"neural:{metric}:0.5*(G1+G2)-REST", "analysis_set": "primary",
            "family": "neural", "metric": metric, "contrast": "0.5*(G1+G2)-REST", "window": "full",
            "n_expected": 26, "n_used": n, "n_flagged_excluded": 0, "n_na_reasons": reason,
            "sensitivity_vacuous": False, "statistic_name": "pratt_signed_rank_Tplus",
            "statistic_value": 5.0 if hl is not None else None,
            "estimate_HL": hl, "ci95_lo": lo, "ci95_hi": hi,
            "alternative": "two-sided", "polarity": None, "mask_applied": False,
            "observable_fraction": 1.0, "p_raw": 0.2 if hl is not None else None,
        })
    for metric in _METRICS:
        rows.append({
            "analysis_id": f"page:{metric}:REST<G1<G2", "analysis_set": "primary", "family": "page",
            "metric": metric, "contrast": "REST<G1<G2", "window": "full",
            "n_expected": 4, "n_used": 4, "n_flagged_excluded": 0, "n_na_reasons": None,
            "sensitivity_vacuous": False, "statistic_name": "Page_L", "statistic_value": 50.0,
            "estimate_HL": None, "ci95_lo": None, "ci95_hi": None, "alternative": "greater",
            "polarity": 1.0, "mask_applied": False, "observable_fraction": 1.0, "p_raw": 0.03,
        })
    return pd.DataFrame(rows)


def _make_motor_control(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    z_by_folder = {f: rng.normal() for f in _FOLDERS}
    for folder in _FOLDERS:
        for phase in ("G1", "REST", "G2"):
            is_outlier_rest = folder == _OUTLIER_FOLDER and phase == "REST"
            rows.append({
                "folder_utc": folder, "measure_id": _MEASURE_ID_BY_FOLDER[folder], "phase": phase,
                "ball_impact_run": 21 if is_outlier_rest else int(rng.integers(1, 10)),
                "paddle_impact_run": 7 if is_outlier_rest else int(rng.integers(1, 10)),
                "immobile_fraction": float(rng.uniform(0.1, 0.9)),
                "endstop_fraction": float(rng.uniform(0.0, 0.5)),
                "endstop_which": str(rng.choice(["0", "225", "both", "none"])),
                "ball_impact_run_z": float(z_by_folder[folder]),
                "ball_impact_run_z_scale": "MeanAD",
                "paddle_impact_run_z": float(z_by_folder[folder]),
                "paddle_impact_run_z_scale": "MAD",
                "immobile_max_run_z": float(z_by_folder[folder]),
                "immobile_max_run_z_scale": "MAD",
                "ball_impact_run_flag": is_outlier_rest,
                "ball_impact_run_flag_scale": "MeanAD",
                "paddle_impact_run_flag": folder == _FOLDERS[2] and phase == "G1",
                "paddle_impact_run_flag_scale": "MAD",
                "MBI_command": float(rng.uniform(-1, 1)),
                "paddle_realized_move_index": float(rng.uniform(-1, 1)),
            })
    return pd.DataFrame(rows)


def _make_electrode_role_summary(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for folder in _FOLDERS:
        for phase in ("G1", "REST", "G2"):
            rows.append({"folder_utc": folder, "phase": phase, "motor_share": float(rng.uniform(0.0, 0.8))})
    return pd.DataFrame(rows)


def _make_mr_diagnostics(rng: np.random.Generator, k_max: int = 40):
    rk_rows, coef_rows = [], []
    cases = ["A", "A", "B", "D"]
    for i, folder in enumerate(_FOLDERS):
        for phase in ("G1", "REST", "G2"):
            m_true = float(rng.uniform(0.3, 0.9))
            for k in range(1, k_max + 1):
                fit = 0.3 * m_true**k
                obs = fit + rng.normal(0, 0.01)
                rk_rows.append({
                    "folder_utc": folder, "phase": phase, "k": float(k),
                    "rk_full": obs, "rk_full_fit_offset": fit,
                })
            coef_rows.append({
                "folder_utc": folder, "phase": phase, "case_table1": cases[i], "rejected_tests": "",
                "m": m_true, "b": 0.3, "tau": 5.0,
                "m_ts_epoch": m_true + float(rng.normal(0, 0.01)),
                "m_sm_epoch": m_true + float(rng.normal(0, 0.01)),
            })
    return pd.DataFrame(rk_rows), pd.DataFrame(coef_rows)


def _fig4(results_df: pd.DataFrame, long_full: pd.DataFrame, neural_mr_coefficients: pd.DataFrame | None = None):
    """Fig. 4 with the arguments main() passes: the four sessions in
    campaign order, the cases of `_make_mr_diagnostics` and the spatial
    minimums 12 and 5."""
    if neural_mr_coefficients is None:
        _, neural_mr_coefficients = _make_mr_diagnostics(np.random.default_rng(3))
    return fig_event_stream_contrasts(
        results_df, long_full, _FOLDERS, neural_mr_coefficients, _SESSION_ORDER_BY_FOLDER, 12, 5,
    )


def test_primary_sessions_reads_the_external_resolution() -> None:
    resolution_none_excluded = _make_resolution()
    qc = _make_session_qc()
    assert _primary_sessions(qc, resolution_none_excluded).all()

    resolution_one_excluded = _make_resolution(excluded_from_primary=[_FOLDERS[1]])
    mask = _primary_sessions(qc, resolution_one_excluded)
    assert list(mask) == [True, False, True, True]


def test_primary_sessions_requires_excluded_from_primary() -> None:
    """A resolution without `excluded_from_primary` stops the figures: it is
    never read as an empty list."""
    with pytest.raises(KeyError, match="excluded_from_primary"):
        _primary_sessions(_make_session_qc(), {"primary_set": "all_26_by_external_resolution"})


def test_valid_branching_folders_requires_the_three_phases() -> None:
    """A phase missing from neural_mr_coefficients.csv stops the figure
    instead of leaving no valid session."""
    _, coef_df = _make_mr_diagnostics(np.random.default_rng(3))
    with pytest.raises(KeyError):
        _valid_branching_folders(coef_df[coef_df["phase"] != "REST"])


def test_valid_branching_folders_stops_on_one_missing_phase() -> None:
    """One session without its G2 row stops the figure: it is never read as
    a session outside the branching contrast."""
    _, coef_df = _make_mr_diagnostics(np.random.default_rng(3))
    one_missing = coef_df[~((coef_df["folder_utc"] == _FOLDERS[1]) & (coef_df["phase"] == "G2"))]
    with pytest.raises(ValueError, match="lacks a phase"):
        _valid_branching_folders(one_missing)


def test_session_day_group_root_stops_on_a_parent_outside_the_ledger() -> None:
    ledger = pd.DataFrame({"folder_utc": ["A", "B"], "relaunch_of": [None, "Z"]})
    with pytest.raises(KeyError):
        _session_day_group_root(ledger)


def test_load_qc_resolution_raises_when_file_missing(tmp_path) -> None:
    with pytest.raises(QCResolutionError):
        _load_qc_resolution(tmp_path / "does_not_exist.yaml")


def test_valid_branching_folders_reads_case_table1_only() -> None:
    """branching_m's per-session
    contrast points are restricted to sessions valid (A/D) in all three phases:
    a read of the already-computed `case_table1` column, not a
    recomputation of any validity test of Supplementary Note 5 of Wilting
    & Priesemann 2018."""
    rng = np.random.default_rng(3)
    _, coef_df = _make_mr_diagnostics(rng)
    valid = _valid_branching_folders(coef_df)
    # fixture cases = ["A", "A", "B", "D"] per session (same case in all
    # 3 phases): folders 0, 1, 3 are valid (A, A, D), folder 2 (B) is not.
    assert valid == {_FOLDERS[0], _FOLDERS[1], _FOLDERS[3]}


def test_fig_campaign_and_qc_excluded_from_primary_only_when_nonempty() -> None:
    """the "excluded from primary" scatter/legend entry on g/h is drawn
    only when the resolution excludes someone, never on an
    empty set."""
    rng = np.random.default_rng(0)
    fig_none_excluded = fig_campaign_and_qc(
        _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
        _N_LAUNCHES, _make_resolution(), _make_manifest(), _POLARITY, _make_results_df(),
        analysis_window_s=_ANALYSIS_WINDOW_S,
    )
    ax_g = fig_none_excluded.axes[3 + len(_METRICS)]
    assert ax_g.get_legend() is None

    fig_excluded = fig_campaign_and_qc(
        _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
        _N_LAUNCHES, _make_resolution(excluded_from_primary=[_FOLDERS[2]]), _make_manifest(), _POLARITY, _make_results_df(),
        analysis_window_s=_ANALYSIS_WINDOW_S,
    )
    ax_g2 = fig_excluded.axes[3 + len(_METRICS)]
    legend_labels2 = [t.get_text() for t in ax_g2.get_legend().get_texts()]
    assert "excluded from primary" in legend_labels2


def test_fig_campaign_and_qc_funnel_refuses_a_registry_other_than_the_ledger() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="registry_all.csv"):
        fig_campaign_and_qc(
            _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
            47, _make_resolution(), _make_manifest(), _POLARITY, _make_results_df(),
            analysis_window_s=_ANALYSIS_WINDOW_S,
        )


def test_fig_campaign_and_qc_funnel_middle_step_is_session_days_not_attempts() -> None:
    # The middle funnel step is the session-days, not the ledger's attempt
    # count. The fixture ledger has 6 session-days (4 completed, 2 not
    # completed, one of them sharing a calendar date with a completed day).
    rng = np.random.default_rng(0)
    fig = fig_campaign_and_qc(
        _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
        _N_LAUNCHES, _make_resolution(), _make_manifest(), _POLARITY, _make_results_df(),
        analysis_window_s=_ANALYSIS_WINDOW_S,
    )
    funnel_ax = fig.axes[-2]
    labels = [t.get_text() for t in funnel_ax.get_yticklabels()]
    assert labels[1] == "Session-days"
    assert [p.get_width() for p in funnel_ax.patches][1] == 6
    assert not any("Campaign attempts" in label for label in labels)


def test_session_day_group_root_splits_same_date_distinct_relaunch_chains() -> None:
    # Two launches sharing a UTC calendar date are still two different
    # session-days when neither is a relaunch of the other: each is its
    # own group root.
    ledger = pd.DataFrame({
        "folder_utc": ["2026-05-04_00-28-00+00-00", "2026-05-04_17-59-00+00-00"],
        "relaunch_of": [None, None],
    })
    roots = _session_day_group_root(ledger)
    assert roots.nunique() == 2
    assert set(roots) == set(ledger["folder_utc"])


def test_session_day_group_root_merges_a_relaunch_into_its_predecessor() -> None:
    ledger = pd.DataFrame({
        "folder_utc": ["A", "B"],
        "relaunch_of": [None, "A"],
    })
    roots = _session_day_group_root(ledger)
    assert list(roots) == ["A", "A"]


def test_fig_campaign_and_qc_timeline_excludes_post_window_and_splits_same_date() -> None:
    # Launches outside the campaign never enter this panel (no legend entry,
    # axis confined to the campaign dates); the same-calendar-date,
    # different-session-day pair still counts as two separate days, drawn
    # on its date one marker above the other.
    rng = np.random.default_rng(0)
    fig = fig_campaign_and_qc(
        _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
        _N_LAUNCHES, _make_resolution(), _make_manifest(), _POLARITY, _make_results_df(),
        analysis_window_s=_ANALYSIS_WINDOW_S,
    )
    timeline_ax = fig.axes[0]
    legend_labels = [t.get_text() for t in timeline_ax.get_legend().get_texts()]
    assert any("completed day (4)" in label for label in legend_labels)
    assert any("day not completed (2)" in label for label in legend_labels)
    assert not any("outside design" in label or "post-window" in label for label in legend_labels)
    _, xhi = timeline_ax.get_xlim()
    import matplotlib.dates as mdates

    assert mdates.num2date(xhi).date() < pd.Timestamp("2026-05-01").date()

    day_markers = [c for c in timeline_ax.collections if c.get_label().startswith(("completed day", "day not completed"))]
    pair = [xy for c in day_markers for xy in c.get_offsets() if xy[0] == mdates.date2num(pd.Timestamp("2026-03-30"))]
    assert len(pair) == 2 and pair[0][1] != pair[1][1]


def test_fig_campaign_and_qc_outlier_panel_draws_both_sets_and_differs() -> None:
    """Panel j draws both `primary` (with pong_013) and
    `sens_excl_pong013` (without it) for every behavioural metric, from
    the rows of results_df, and
    the two must land at different x positions (the point
    is that the reader sees the result move), never silently collapsed
    to one series."""
    rng = np.random.default_rng(0)
    results_df = _make_results_df()
    fig = fig_campaign_and_qc(
        _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
        _N_LAUNCHES, _make_resolution(), _make_manifest(), _POLARITY, results_df,
        analysis_window_s=_ANALYSIS_WINDOW_S,
    )
    ax_j = fig.axes[-1]
    assert ax_j.get_yticks().tolist() == list(range(len(_METRICS)))
    # One child axes per metric, each with its own x scale (the metrics
    # have different units); the points are drawn in the child axes.
    assert len(ax_j.child_axes) == len(_METRICS)
    point_lines = [line for child in ax_j.child_axes for line in child.get_lines()
                   if len(line.get_xdata()) == 1 and line.get_marker() == "o"]
    x_positions = sorted(line.get_xdata()[0] for line in point_lines)
    # 3 metrics x 2 analysis_sets = 6 point estimates; primary and
    # sens_excl_pong013 use disjoint HL values in the fixture (0.05/-0.05/
    # 0.05... vs 0.45), so at least one pair must differ.
    assert len(x_positions) == 2 * len(_METRICS)
    assert len(set(x_positions)) > 1
    legend_labels = {t.get_text() for t in ax_j.get_legend().get_texts()}
    assert legend_labels == {"primary set (n = 4)", "sensitivity set (n = 3)"}
    points = point_lines
    assert len({line.get_color() for line in points}) == 1  # one colour, colour marks phases elsewhere
    assert sorted(line.get_markerfacecolor() == "white" for line in points) == [False] * 3 + [True] * 3
    # Same convention as c/d/e: no session is named in a main figure.
    assert "pong_013" not in _all_texts(fig)


def test_fig_behavioural_contrasts_stops_on_a_missing_results_row() -> None:
    """A within-phase row missing from results.csv stops Fig. 3 instead of
    dropping its HL line."""
    rng = np.random.default_rng(1)
    long_df = _make_long_df(rng)
    results_df = _make_results_df()
    results_df = results_df[results_df["analysis_id"] != "intrarun:hit_miss:REST"]
    with pytest.raises(ValueError, match="expected one results.csv row, found 0"):
        fig_behavioural_contrasts(results_df, _make_window_diffs(long_df), _METRICS, _SESSION_ORDER_BY_MEASURE_ID, _POLARITY)


def test_fig_campaign_and_qc_requires_the_polarity_of_each_metric() -> None:
    rng = np.random.default_rng(0)
    polarity = {m: v for m, v in _POLARITY.items() if m != "ace_ratio"}
    with pytest.raises(KeyError, match="ace_ratio"):
        fig_campaign_and_qc(
            _make_long_full(rng), _make_session_qc(), _make_motor_control(rng), _make_attempt_ledger(),
            _N_LAUNCHES, _make_resolution(), _make_manifest(), polarity, _make_results_df(),
            analysis_window_s=_ANALYSIS_WINDOW_S,
        )


def test_fig_behavioural_contrasts_never_draws_mean_se_or_two_estimators() -> None:
    """The difference panels use only the estimate and interval of
    results.csv, never a mean+-SE line or a second estimator in the same
    panel."""
    rng = np.random.default_rng(1)
    long_df = _make_long_df(rng)
    fig = fig_behavioural_contrasts(
        _make_results_df(), _make_window_diffs(long_df), _METRICS, _SESSION_ORDER_BY_MEASURE_ID, _POLARITY
    )
    diff_axes = fig.axes[2::3]
    for ax in diff_axes:
        markers = {line.get_marker() for line in ax.get_lines() if line.get_marker() not in (None, "None")}
        assert "-" not in markers  # no connected mean+-SE line style


def test_fig_behavioural_contrasts_center_panel_endpoint_is_hl_anchored() -> None:
    """The trajectory endpoint is med(T1) + polarity*estimate_HL, not the
    observed T2 median; the T1 point is the panel's only filled marker and
    the endpoint is open."""
    rng = np.random.default_rng(1)
    long_df = _make_long_df(rng)
    window_diffs = _make_window_diffs(long_df)
    results_df = _make_results_df()
    fig = fig_behavioural_contrasts(
        results_df, window_diffs, _METRICS, _SESSION_ORDER_BY_MEASURE_ID, _POLARITY
    )
    metric = _METRICS[0]
    ax_traj = fig.axes[1]  # first metric row's center panel
    mwd = window_diffs[(window_diffs["metric"] == metric) & (window_diffs["phase"] == "G1")]
    med_t1 = float(mwd["T1"].dropna().median())
    row = results_df[
        (results_df["analysis_set"] == "primary") & (results_df["metric"] == metric)
        & (results_df["family"] == "intrarun") & (results_df["contrast"] == "G1")
    ].iloc[0]
    expected_endpoint = med_t1 + _POLARITY[metric] * float(row["estimate_HL"])

    # The filled T1 point is drawn via errorbar.
    from matplotlib.container import ErrorbarContainer
    t1_ys = [
        float(c.lines[0].get_ydata()[0])
        for c in ax_traj.containers
        if isinstance(c, ErrorbarContainer)
    ]
    assert any(abs(y - med_t1) < 1e-9 for y in t1_ys)

    # The open endpoint is a plotted point, never filled.
    open_endpoints = [
        line for line in ax_traj.get_lines()
        if line.get_marker() == "o" and line.get_markerfacecolor() == "none"
    ]
    assert any(abs(float(line.get_ydata()[0]) - expected_endpoint) < 1e-9 for line in open_endpoints)


def test_fig_behavioural_contrasts_right_panel_polarity_applied_campaign_order() -> None:
    """The right panel is x = session (campaign order), one position per
    session with a tick every five, y = polarity*(T2-T1)."""
    rng = np.random.default_rng(1)
    long_df = _make_long_df(rng)
    fig = fig_behavioural_contrasts(
        _make_results_df(), _make_window_diffs(long_df), _METRICS, _SESSION_ORDER_BY_MEASURE_ID, _POLARITY
    )
    diff_axes = fig.axes[2::3]
    n_sessions = len(_SESSION_ORDER_BY_MEASURE_ID)
    for ax in diff_axes:
        assert list(ax.get_xticks()) == list(range(0, n_sessions, 5))
        assert ax.get_xlim() == (-1.0, float(n_sessions))
        assert "campaign order" in ax.get_xlabel()
        assert "polarity-applied" in ax.get_ylabel().lower()
        zero = [line for line in ax.get_lines() if line.get_ydata()[0] == 0.0 and line.get_linestyle() == "-"]
        assert zero  # the zero line is solid; the HL lines are dashed


def test_fig_behavioural_contrasts_right_panel_has_hl_dashed_lines() -> None:
    """The difference panel draws a dashed horizontal
    line at each phase's estimate_HL (results.csv's own number, never
    recomputed), with a dashed "Hodges–Lehmann estimate" legend entry."""
    rng = np.random.default_rng(1)
    long_df = _make_long_df(rng)
    results_df = _make_results_df()
    fig = fig_behavioural_contrasts(
        results_df, _make_window_diffs(long_df), _METRICS, _SESSION_ORDER_BY_MEASURE_ID, _POLARITY
    )
    metric = _METRICS[0]
    ax_diff = fig.axes[2]  # first metric row's right panel
    expected_hls = set(
        results_df[
            (results_df["analysis_set"] == "primary") & (results_df["metric"] == metric)
            & (results_df["family"] == "intrarun")
        ]["estimate_HL"]
    )
    dashed_ys = {
        round(float(line.get_ydata()[0]), 9)
        for line in ax_diff.get_lines()
        if line.get_linestyle() == "--"
    }
    assert expected_hls <= {round(y, 9) for y in dashed_ys}
    legend_text = [t.get_text() for legend in fig.legends for t in legend.get_texts()]
    assert "Hodges–Lehmann estimate" in legend_text


def test_fig_event_stream_contrasts_states_the_verdict_in_panel_a() -> None:
    """The eligibility panel (a) carries the burst_rate/burst_participation
    verdict in one line; its reasons are in the legend of the figure."""
    rng = np.random.default_rng(2)
    fig = _fig4(_make_results_df(), _make_long_full(rng))
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 4  # 2x2: eligibility, fano, branching_m, event_rate
    assert fig.axes[0].get_title() == "Network bursts estimable in 0 of 4 sessions"
    all_text = " ".join(_all_texts(fig).split())
    assert "n_eligible" not in all_text and "IBeIth" not in all_text


def test_fig_event_stream_contrasts_unbounded_ci_is_text_not_point() -> None:
    """An unbounded interval is never drawn as a point: branching_m's
    (-Inf, +Inf) row must render as English text, not an errorbar
    marker."""
    rng = np.random.default_rng(2)
    fig = _fig4(_make_results_df(), _make_long_full(rng))
    branching_ax = fig.axes[2]  # a (eligibility), b (fano), c (branching_m), d (event_rate)
    texts = [t.get_text() for t in branching_ax.texts]
    assert any("CI unbounded" in t for t in texts)


def test_fig_event_stream_contrasts_never_renders_p_values() -> None:
    rng = np.random.default_rng(2)
    fig = _fig4(_make_results_df(), _make_long_full(rng))
    all_text = _all_texts(fig)
    assert "p_raw" not in all_text and "p=" not in all_text and "p =" not in all_text


def test_fig_event_stream_contrasts_fano_shows_per_session_dots() -> None:
    """fano's G1/REST/G2 columns and Δ column all show
    per-session raw points behind the HL/CI, not the CI alone."""
    rng = np.random.default_rng(2)
    fig = _fig4(_make_results_df(), _make_long_full(rng))
    fano_ax = fig.axes[1]  # a (eligibility), b (fano), c (branching_m), d (event_rate)
    from matplotlib.collections import PathCollection
    n_points = sum(len(c.get_offsets()) for c in fano_ax.collections if isinstance(c, PathCollection))
    assert n_points == 4 * len(_FOLDERS)  # 3 phase columns + 1 delta column, one dot per folder each


def test_fig_event_stream_contrasts_session_lines_pass_through_the_session_dots() -> None:
    """Each grey line joins the dots of one session, so that a session can
    be followed from one phase to the next."""
    from matplotlib.collections import PathCollection

    rng = np.random.default_rng(2)
    fig = _fig4(_make_results_df(), _make_long_full(rng))
    n_lines = 0
    for ax in fig.axes[1:3]:  # b (fano), c (branching_m)
        dots = {tuple(np.round(xy, 9)) for c in ax.collections if isinstance(c, PathCollection) for xy in c.get_offsets()}
        for line in ax.get_lines():
            if line.get_color() == "#aaaaaa":
                n_lines += 1
                assert all(tuple(np.round(xy, 9)) in dots for xy in line.get_xydata())
    assert n_lines > 0


def test_fig_event_stream_contrasts_branching_m_restricted_to_valid_sessions() -> None:
    """branching_m's per-session points are drawn only in the phases valid
    (A or D) in `neural_mr_coefficients.csv`, since s04 writes the value of
    a phase in case B or C too. The grey per-session line and the
    Game − Rest column are further restricted to the sessions valid in all
    three phases."""
    rng = np.random.default_rng(2)
    _, coef_df = _make_mr_diagnostics(rng)
    long_full = _make_long_full(rng)
    invalid_folder = _FOLDERS[2]  # case "B" in _make_mr_diagnostics's fixture, all three phases
    long_full.loc[
        (long_full["folder_utc"] == invalid_folder) & (long_full["metric"] == "branching_m"), "value"
    ] = np.nan
    fig = _fig4(_make_results_df(), long_full, coef_df)
    branching_ax = fig.axes[2]
    from matplotlib.collections import PathCollection
    n_points = sum(len(c.get_offsets()) for c in branching_ax.collections if isinstance(c, PathCollection))
    # 3 valid folders (0, 1, 3) x 3 phase columns, plus 3 delta points.
    assert n_points == 3 * 3 + 3


def test_fig_event_stream_contrasts_eligibility_panel_campaign_order() -> None:
    """The eligibility panel bars are x = campaign order,
    with explicit ticks, and reference lines at the primary and
    sensitivity spatial minimums."""
    rng = np.random.default_rng(2)
    fig = _fig4(_make_results_df(), _make_long_full(rng))
    elig_ax = fig.axes[0]
    assert list(elig_ax.get_xticks()) == list(range(0, len(_FOLDERS), 5))
    assert elig_ax.get_xlim() == (-1.0, float(len(_FOLDERS)))
    assert "campaign order" in elig_ax.get_xlabel()
    dashed = [line for line in elig_ax.get_lines() if line.get_linestyle() == "--"]
    assert any(abs(float(line.get_ydata()[0]) - 12) < 1e-9 for line in dashed)


def test_fig_event_stream_contrasts_stops_when_a_session_enters_a_network_burst_contrast() -> None:
    """Panel a states that both network-burst contrasts are not estimable,
    so a row with n_used > 0 stops the figure."""
    results_df = _make_results_df()
    results_df.loc[results_df["metric"] == "burst_participation", "n_used"] = 3
    with pytest.raises(ValueError, match="Fig. 4a states that burst_participation is not estimable"):
        _fig4(results_df, _make_long_full(np.random.default_rng(2)))


def test_fig_event_stream_contrasts_stops_on_a_missing_results_row() -> None:
    """A neural row missing from results.csv stops the figure: no panel
    shows a placeholder in its place."""
    results_df = _make_results_df()
    results_df = results_df[~((results_df["family"] == "neural") & (results_df["metric"] == "fano"))]
    with pytest.raises(ValueError, match="expected one results.csv row, found 0"):
        _fig4(results_df, _make_long_full(np.random.default_rng(2)))


def test_fig_event_stream_contrasts_event_rate_draws_the_primary_sessions_only() -> None:
    """Panel d shows the primary sessions, like the other three panels."""
    from matplotlib.collections import PathCollection

    _, coef_df = _make_mr_diagnostics(np.random.default_rng(3))
    fig = fig_event_stream_contrasts(
        _make_results_df(), _make_long_full(np.random.default_rng(2)), _FOLDERS[:3], coef_df,
        _SESSION_ORDER_BY_FOLDER, 12, 5,
    )
    er_ax = fig.axes[3]
    n_points = sum(len(c.get_offsets()) for c in er_ax.collections if isinstance(c, PathCollection))
    assert n_points == 3 * 3  # 3 primary sessions x 3 phases


def test_fig_event_stream_contrasts_is_deterministic_across_processes(tmp_path) -> None:
    """Two independent runs of s06 on the same
    input must render byte-identical PNGs: no source of randomness in
    the figures. A same-process double-call cannot exercise this: within
    one Python process the string-hash seed (and therefore a `set`'s
    iteration order) is fixed for the process's whole lifetime, so a
    z-order of overlapping artists that follows a set's order is
    invisible to a same-process comparison. It needs two
    subprocesses with different PYTHONHASHSEED. The b/c panels of
    s06_figs.py, for instance, take their row order from `sorted(...)` of
    a set of folders: with `list(...)`, hash randomization would give a
    different row (hence z-) order, and a different PNG, in every
    process.
    """
    rng = np.random.default_rng(2)
    results_df = _make_results_df()
    long_full = _make_long_full(rng)
    _, coef_df = _make_mr_diagnostics(np.random.default_rng(3))
    results_path = tmp_path / "results.csv"
    long_full_path = tmp_path / "long_full.csv"
    coef_path = tmp_path / "neural_mr_coefficients.csv"
    results_df.to_csv(results_path, index=False)
    long_full.to_csv(long_full_path, index=False)
    coef_df.to_csv(coef_path, index=False)

    repo_root = Path(__file__).resolve().parents[2]
    script = tmp_path / "render.py"
    script.write_text(
        "import sys\n"
        "import pandas as pd\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "from cl1.s06_figs import fig_event_stream_contrasts\n"
        "results_df = pd.read_csv(sys.argv[1])\n"
        "long_full = pd.read_csv(sys.argv[2])\n"
        "coef = pd.read_csv(sys.argv[4])\n"
        "fig = fig_event_stream_contrasts(\n"
        f"    results_df, long_full, {list(_FOLDERS)!r}, coef,\n"
        f"    {dict(_SESSION_ORDER_BY_FOLDER)!r}, 12, 5,\n"
        ")\n"
        "fig.savefig(sys.argv[3], dpi=100)\n",
        encoding="utf-8",
    )

    png_a = tmp_path / "a.png"
    png_b = tmp_path / "b.png"
    for seed, png in (("1", png_a), ("2", png_b)):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(repo_root)}
        subprocess.run(
            [sys.executable, str(script), str(results_path), str(long_full_path), str(png), str(coef_path)],
            check=True, env=env, cwd=repo_root,
        )
    assert png_a.read_bytes() == png_b.read_bytes()


def test_fig_mr_diagnostics_has_case_distribution_panel(tmp_path) -> None:
    """Supplementary Fig. 1 shows the A-D case distribution, which is
    what explains where the branching_m contrast's small n comes from."""
    rng = np.random.default_rng(3)
    rk_df, coef_df = _make_mr_diagnostics(rng)
    diagnostics_dir = tmp_path / "diagnostics"
    diagnostics_dir.mkdir()
    rk_df.to_csv(diagnostics_dir / "neural_mr_rk_curves.csv", index=False)
    coef_df.to_csv(diagnostics_dir / "neural_mr_coefficients.csv", index=False)

    fig = fig_mr_diagnostics(diagnostics_dir, _make_session_qc(), _make_resolution(), bin_ms=50)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 4  # r_k, residuals, case distribution, ts/sm agreement

    case_ax = fig.axes[2]
    xticklabels = [t.get_text() for t in case_ax.get_xticklabels()]
    assert xticklabels == ["A", "B", "C", "D"]
    assert "contrast" not in " ".join(t.get_text() for t in case_ax.texts)


def test_fig_mr_diagnostics_missing_file_raises_clear_error(tmp_path) -> None:
    empty_dir = tmp_path / "diagnostics"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        fig_mr_diagnostics(empty_dir, _make_session_qc(), _make_resolution(), bin_ms=50)


def test_fig_stereotypy_and_motor_joint_panel_marks_the_ball_flagged_phase() -> None:
    """The joint panel (ball run x paddle run) rings the phase flagged on
    the ball signal and labels it with its session number, as on the
    session axes of the other figures, never with its measure_id."""
    rng = np.random.default_rng(4)
    fig = fig_stereotypy_and_motor(
        _make_motor_control(rng), _make_electrode_role_summary(rng), _make_session_qc(),
        motor_electrodes=(14, 59),
    )
    joint_ax = fig.axes[2]  # a (ball), b (paddle), c (joint), d (mobile_fraction), e (MBI)
    assert "paddle-plateau" in joint_ax.get_ylabel().lower()
    labels = " ".join(t.get_text() for t in joint_ax.texts)
    assert "Session 2, Rest" in labels  # session_order 1 (0-based) in _make_session_qc
    assert "pong_013" not in labels


def test_fig_stereotypy_and_motor_paddle_panel_is_endstop_scatter() -> None:
    """Panel b is x=paddle_impact_run, y=endstop_fraction,
    with flagged points annotated by endstop_which ("0"/"225"/"both"/
    "none", s07's own classification)."""
    rng = np.random.default_rng(4)
    motor_control = _make_motor_control(rng)
    fig = fig_stereotypy_and_motor(
        motor_control, _make_electrode_role_summary(rng), _make_session_qc(), motor_electrodes=(14, 59)
    )
    paddle_ax = fig.axes[1]
    assert paddle_ax.get_xlabel() == "Paddle-plateau (hits)"
    assert paddle_ax.get_ylabel() == "End-stop occupancy (fraction)"
    flagged = motor_control[motor_control["paddle_impact_run_flag"]]
    assert len(flagged) == 1
    annotated = [t for t in paddle_ax.texts if t.get_text() != "b"]
    assert [t.get_text() for t in annotated] == [str(v) for v in flagged["endstop_which"]]
    # Each label sits next to its own point, within 6 pt plus its own size.
    assert all(max(abs(o) for o in t.xyann) <= 6 for t in annotated)


def test_fig_stereotypy_and_motor_flags_sit_on_their_own_points() -> None:
    """Panel a rings the ball flag, panel b the paddle flag, each over the
    flagged point itself, with one neutral marker; panel d has none. The
    flags come from motor_control.csv."""
    rng = np.random.default_rng(4)
    motor_control = _make_motor_control(rng)
    fig = fig_stereotypy_and_motor(
        motor_control, _make_electrode_role_summary(rng), _make_session_qc(), motor_electrodes=(14, 59)
    )
    ax_ball, ax_paddle, _, ax_dwell = fig.axes[:4]

    def rings(ax):
        return [c for c in ax.collections if len(c.get_offsets()) and (c.get_facecolors().size == 0)]

    (ball_ring,) = rings(ax_ball)
    ball_points = np.concatenate([c.get_offsets() for c in ax_ball.collections if c is not ball_ring])
    for xy in ball_ring.get_offsets():
        assert any(np.allclose(xy, p) for p in ball_points)
    flagged_ball = motor_control.loc[motor_control["ball_impact_run_flag"], "ball_impact_run"].tolist()
    assert ball_ring.get_offsets()[:, 1].tolist() == flagged_ball
    (paddle_ring,) = rings(ax_paddle)
    flagged_paddle = motor_control.loc[motor_control["paddle_impact_run_flag"], ["paddle_impact_run", "endstop_fraction"]]
    assert np.allclose(paddle_ring.get_offsets(), flagged_paddle.to_numpy())
    assert rings(ax_dwell) == []
    legend_labels = [t.get_text() for t in ax_ball.get_legend().get_texts()]
    assert "flagged phase" in legend_labels


def test_fig_rally_temporal_positions_draws_points_inside_domain() -> None:
    """Supplementary Fig. 3 draws its points inside the domain: the check
    is on the drawn points, not only on the axis limits, which would not
    notice absolute start times drawn outside."""
    rng = np.random.default_rng(5)
    fig = fig_rally_temporal_positions(_make_rally_durations(rng), (0.0, 2700.0), (0, 600), (2100, 2700))
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 3
    for ax in fig.axes:
        assert ax.get_xlim() == (0.0, 2700.0)
        collections = ax.collections
        assert collections, "expected at least one drawn PathCollection"
        offsets = np.concatenate([c.get_offsets() for c in collections])
        assert len(offsets) > 0
        xs = offsets[:, 0]
        assert (xs >= 0.0).all() and (xs < 2700.0).all()


def test_fig_rally_temporal_positions_ace_band_shows_zero_duration_rallies() -> None:
    """A plain log scale cannot represent an ace's duration_s == 0:
    those points would vanish off the bottom of the axis. This checks
    that they are drawn: a scatter point sits at y == 0.0, an axhspan shades
    the ace band from -`_ACE_BAND_HI_S` to `_ACE_BAND_HI_S`, and panel a names
    T1 and T2."""
    from cl1.s06_figs import _ACE_BAND_HI_S

    rng = np.random.default_rng(5)
    rally_durations = _make_rally_durations(rng)
    ace_rows = pd.DataFrame([
        {"folder_utc": "f01", "phase": phase, "length": 0, "duration_s": 0.0, "t_start_rel_s": 300.0}
        for phase in ("G1", "REST", "G2")
    ])
    rally_durations = pd.concat([rally_durations, ace_rows], ignore_index=True)
    fig = fig_rally_temporal_positions(rally_durations, (0.0, 2700.0), (0, 600), (2100, 2700))
    for ax in fig.axes:
        collections = ax.collections
        offsets = np.concatenate([c.get_offsets() for c in collections])
        ys = offsets[:, 1]
        assert (ys == 0.0).any()  # the ace point is plotted, not dropped off-axis
        ace_spans = [p for p in ax.patches if p.get_y() == -_ACE_BAND_HI_S and p.get_height() == 2 * _ACE_BAND_HI_S]
        assert len(ace_spans) == 1
    # T1 and T2 are named over their bands in a; the ace band is
    # explained in the legend of the figure, with no line of text under it.
    assert {"T1", "T2"} <= {t.get_text() for t in fig.axes[0].texts}
    assert fig.texts == []
    assert [ax.get_xlabel() != "" for ax in fig.axes] == [False, False, True]


@pytest.mark.skipif(_JOURNAL_FONT is None, reason="main() stops without Arial, Helvetica or Liberation Sans")
def test_main_writes_exactly_the_six_figures(tmp_path, monkeypatch) -> None:
    """main() writes exactly the six figures
    named in design.yaml figures.main + figures.supplementary, nothing
    extra."""
    import cl1.s06_figs as s06

    output_dir = tmp_path / "output"
    diagnostics_dir = output_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True)
    figures_dir = output_dir / "figures"

    rng = np.random.default_rng(6)
    long_df = _make_long_df(rng)
    long_full = _make_long_full(rng)
    pd.concat([long_df, long_full], ignore_index=True).to_csv(output_dir / "long.csv", index=False)
    _make_rally_durations(rng).to_csv(output_dir / "rally_durations.csv", index=False)
    _make_results_df().to_csv(output_dir / "results.csv", index=False)
    _make_session_qc().to_csv(diagnostics_dir / "qc_session_note.csv", index=False)
    _make_attempt_ledger().to_csv(diagnostics_dir / "attempt_ledger.csv", index=False)
    _make_attempt_ledger().to_csv(diagnostics_dir / "registry_all.csv", index=False)
    _make_motor_control(rng).to_csv(diagnostics_dir / "motor_control.csv", index=False)
    _make_electrode_role_summary(rng).to_csv(diagnostics_dir / "electrode_role_summary.csv", index=False)
    roles = ["motor_up"] * 7 + ["motor_down"] * 7 + ["unassigned"] * 45
    pd.DataFrame(
        [{"folder_utc": f, "phase": p, "role": r} for f in _FOLDERS for p in ("G1", "REST", "G2") for r in roles]
    ).to_csv(diagnostics_dir / "electrode_role_rates.csv", index=False)
    rk_df, coef_df = _make_mr_diagnostics(rng)
    rk_df.to_csv(diagnostics_dir / "neural_mr_rk_curves.csv", index=False)
    coef_df.to_csv(diagnostics_dir / "neural_mr_coefficients.csv", index=False)
    _make_window_diffs(long_df).to_csv(diagnostics_dir / "behaviour_window_differences.csv", index=False)

    resolution_path = tmp_path / "qc_resolution.yaml"
    resolution_path.write_text(yaml.safe_dump(_make_resolution()), encoding="utf-8")

    manifest = _make_manifest()
    manifest["analysis_code_hash"] = "fixture"
    manifest.to_parquet(output_dir / "manifest.parquet", index=False)

    monkeypatch.setattr(s06, "_DEFAULT_OUTPUT_DIR", output_dir)
    monkeypatch.setattr(s06, "_DEFAULT_DIAGNOSTICS_DIR", diagnostics_dir)
    monkeypatch.setattr(s06, "_DEFAULT_FIGURES_DIR", figures_dir)
    monkeypatch.setattr(s06, "_DEFAULT_QC_RESOLUTION_PATH", resolution_path)
    # The manifest and code-hash guards have their own tests; this
    # fixture's manifest carries a fixed placeholder hash, not the hash of
    # the running code tree.
    monkeypatch.setattr(s06, "_assert_manifest_matches_running_code", lambda manifest: None)
    monkeypatch.setattr(s06, "_assert_config_sha256_matches_running_design", lambda manifest: None)

    s06.main()

    written = {p.stem for p in figures_dir.glob("*.png")}
    expected = {
        "campaign_and_qc", "behavioural_contrasts", "event_stream_contrasts",
        "mr_diagnostics", "stereotypy_and_motor", "rally_temporal_positions",
    }
    assert written == expected


def test_motor_electrode_count_reads_the_roles_of_each_phase() -> None:
    """The label of Supplementary Fig. 2f counts the motor electrodes
    (motor_up and motor_down) and all electrodes of a phase."""
    roles = ["motor_up", "motor_down", "sensory", "unassigned"]
    rates = pd.DataFrame(
        [{"folder_utc": f, "phase": p, "role": r} for f in ("s1", "s2") for p in ("G1", "REST", "G2") for r in roles]
    )
    assert _motor_electrode_count(rates) == (2, 4)


def test_motor_electrode_count_stops_when_phases_differ() -> None:
    rates = pd.DataFrame([
        {"folder_utc": "s1", "phase": "G1", "role": "motor_up"},
        {"folder_utc": "s1", "phase": "G1", "role": "unassigned"},
        {"folder_utc": "s1", "phase": "REST", "role": "unassigned"},
        {"folder_utc": "s1", "phase": "REST", "role": "unassigned"},
    ])
    with pytest.raises(ValueError, match="one label"):
        _motor_electrode_count(rates)


def test_supplementary_labels_follow_their_inputs(tmp_path) -> None:
    """The bin width of Supplementary Fig. 1a-b and the electrode counts of
    Supplementary Fig. 2f come from the arguments, not from text in the
    code."""
    rng = np.random.default_rng(5)
    rk_df, coef_df = _make_mr_diagnostics(rng)
    diagnostics_dir = tmp_path / "diagnostics"
    diagnostics_dir.mkdir()
    rk_df.to_csv(diagnostics_dir / "neural_mr_rk_curves.csv", index=False)
    coef_df.to_csv(diagnostics_dir / "neural_mr_coefficients.csv", index=False)
    fig = fig_mr_diagnostics(diagnostics_dir, _make_session_qc(), _make_resolution(), bin_ms=100)
    assert fig.axes[0].get_xlabel() == fig.axes[1].get_xlabel() == "Lag k (100-ms bins)"

    fig = fig_stereotypy_and_motor(
        _make_motor_control(rng), _make_electrode_role_summary(rng), _make_session_qc(), motor_electrodes=(3, 10)
    )
    assert fig.axes[5].get_ylabel().endswith("(3 of 10)")


def test_main_stops_without_the_journal_font(monkeypatch) -> None:
    """The figures of the paper use Arial or Helvetica (Liberation Sans,
    with the metrics of Arial, where neither is installed): main() refuses
    to draw them in another typeface, before it reads any input."""
    import cl1.s06_figs as s06

    monkeypatch.setattr(s06, "_JOURNAL_FONT", None)
    with pytest.raises(RuntimeError, match="Arial"):
        s06.main()


def test_save_figure_stops_on_a_figure_wider_than_the_print_width(tmp_path) -> None:
    """A figure whose drawing reaches past the print width is never saved:
    printed at 180 mm it would be scaled down, and its 8 pt text with it.
    A narrower one is saved at least 180 mm wide (300 dpi at the print
    width), as an RGB PNG with a PDF beside it."""
    from PIL import Image

    from cl1.s06_figs import save_figure

    narrow = plt.figure(figsize=(5.0, 2.0))
    narrow.add_axes((0.1, 0.1, 0.8, 0.8))
    save_figure(narrow, tmp_path / "narrow.png")
    with Image.open(tmp_path / "narrow.png") as png:
        assert png.mode == "RGB"
        assert [round(d) for d in png.info["dpi"]] == [300, 300]
    width_mm = plt.imread(tmp_path / "narrow.png").shape[1] / 300 * 25.4
    assert 180.0 <= width_mm <= 180.5
    assert (tmp_path / "narrow.pdf").exists()

    wide = plt.figure(figsize=(7.5, 2.0))
    wide.add_axes((0.0, 0.1, 1.0, 0.8))
    with pytest.raises(ValueError, match="mm wide"):
        save_figure(wide, tmp_path / "wide.png")
    assert not (tmp_path / "wide.png").exists()
