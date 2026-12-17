"""Unit tests of s04_neural: LOWESS and the logIEI thresholds, channel and
network bursts, the NA rules, the Fano factor, the branching ratio and its
diagnostics, the stimulation mask, and main() on a small synthetic run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import cl1.s04_neural as s04_neural
from cl1.s04_neural import (
    BranchingResult,
    ChannelBurst,
    NetworkBurst,
    NetworkBurstOverlapError,
    _adaptive_log_threshold,
    _bin_fully_observable_mask,
    _epoch_bin_counts,
    _iei_censored_mask,
    _lowess_wls,
    _translate_blind_windows,
    assemble_electrode_role_rates,
    blind_windows,
    branching_epoch_diagnostics,
    branching_ratio,
    branching_tau_na_reason,
    burst_participation,
    burst_rate,
    channel_bursts,
    electrode_role_summary,
    fano,
    load_electrode_role_map,
    logiei_thresholds,
    network_bursts,
    observable_fraction,
)

_LOGIEI_KWARGS = dict(
    bin_width_log10=0.1,
    span_bins=5,
    peak_min_distance_bins=2,
    intra_burst_peak_max_ms=100.0,
    void_min=0.70,
    ieith_exclusion_ms=1000.0,
    round_decimals=9,
)


_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_VALIDITY = yaml.safe_load(s04_neural._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))["neural"]["branching"][
    "validity_tests_note5"
]


def test_logiei_golden_fixture_lowess() -> None:
    """Run the package's LOWESS smoothing (degree 1, tricube weights,
    span = 5 bins, 0 robust iterations) on a versioned input fixture
    (`fixtures/lowess_input.csv`) and compare against a golden output
    (`fixtures/lowess_golden_python.csv`) produced by an independent,
    third-party implementation.

    Provenance: the reference is MATLAB smooth(x, y, 5, 'lowess') or a
    documented equivalent.
    `statsmodels.nonparametric.smoothers_lowess.lowess` implements the
    same Cleveland (1979) LOWESS
    method MathWorks documents for `'lowess'` (local regression, WLS, a
    1st degree polynomial); called with `it=0` (no robustness iterations)
    and `frac=5/n` (a 5-point span, matching design.yaml
    `neural.burst_logIEI.smoothing.span_bins`) it is that documented
    equivalent. It is an independent third-party implementation that
    does not call `_lowess_wls` or import anything from `cl1.s04_neural`.

    The golden csv was generated once by `fixtures/make_lowess_golden.py`,
    run by hand in a separate venv (statsmodels is not a cl1/ dependency).
    Neither this test nor the package under test regenerates it.
    """
    inputs = pd.read_csv(_FIXTURES_DIR / "lowess_input.csv", comment="#")
    golden = pd.read_csv(_FIXTURES_DIR / "lowess_golden_python.csv", comment="#")
    assert set(inputs["case_id"]) == {"real_channel62_REST_20260414", "edge_loaded", "flat_repeated_y"}

    for case_id, group in inputs.groupby("case_id", sort=False):
        result = _lowess_wls(
            group["x"].to_numpy(dtype=float),
            group["y"].to_numpy(dtype=float),
            span=5,
        )
        ref = golden.loc[golden["case_id"] == case_id, "ys_ref"].to_numpy(dtype=float)
        assert result == pytest.approx(ref, abs=1e-9), f"case_id={case_id!r}"


def test_logiei_bimodal_histogram_expected_ieith() -> None:
    """On a synthetic bimodal log10(IEI) histogram (bin width 0.1 in
    log10 ms) with a known intra-burst peak (~5 ms) and a well-separated
    second peak (~300 ms), the gap between them is empty ->
    the first local minimum reached is immediately adjacent to the
    intra-burst peak, with void = 1 (g(min) == 0), above 0.70.
    """
    intervals_ms = np.array([10**0.7] * 30 + [10**2.48] * 25)

    threshold_ms, void = _adaptive_log_threshold(
        intervals_ms,
        bin_width_log10=_LOGIEI_KWARGS["bin_width_log10"],
        span_bins=_LOGIEI_KWARGS["span_bins"],
        peak_min_distance_bins=_LOGIEI_KWARGS["peak_min_distance_bins"],
        void_min=_LOGIEI_KWARGS["void_min"],
        round_decimals=_LOGIEI_KWARGS["round_decimals"],
        peak1_max_ms=100.0,
    )

    assert void == pytest.approx(1.0)
    assert 5.0 < threshold_ms < 200.0


def test_logiei_two_threshold_rule_and_merge() -> None:
    """On a constructed event sequence, verify the two-threshold burst
    rule: if IEIth_c <= 100 ms, bursts are runs with IEI < IEIth_c; if
    IEIth_c > 100 ms, each 100 ms core is extended to the full extent of
    the IEIth_c-run that contains it, and the resulting extended runs
    are then merged wherever they overlap, so consecutive cores stay
    merged into one burst through any number of intervening gaps below
    IEIth_c, not just a single gap. min_events_burst = 5.
    """
    # Simple rule (IEIth = 50 <= 100): two clusters of 5 events (IEI=10ms
    # each), separated by a 4.96s gap -> two independent 5-event bursts.
    events_simple = [0.0, 0.01, 0.02, 0.03, 0.04, 5.0, 5.01, 5.02, 5.03, 5.04]
    simple = channel_bursts(events_simple, 50.0, channel=1, min_events_burst=5, core_iei_ms=100.0)
    assert [(round(b.t_start, 3), round(b.t_end, 3), b.n_events) for b in simple] == [
        (0.0, 0.04, 5),
        (5.0, 5.04, 5),
    ]

    # Two-threshold rule (IEIth = 150 > 100): two 100ms-cores of 3 events
    # each (20ms gaps), separated by a single 139ms gap (< 150ms) -> merge
    # into one 6-event burst.
    events_merge = [0.0, 0.02, 0.04, 0.179, 0.199, 0.219]
    merged = channel_bursts(events_merge, 150.0, channel=2, min_events_burst=5, core_iei_ms=100.0)
    assert len(merged) == 1
    assert merged[0].n_events == 6
    assert merged[0].t_start == pytest.approx(0.0)
    assert merged[0].t_end == pytest.approx(0.219)

    # Same shape, but the connecting gap (200ms) is >= IEIth (150ms): no
    # merge, and each 3-event core falls below min_events_burst -> dropped.
    events_no_merge = [0.0, 0.02, 0.04, 0.24, 0.26, 0.28]
    not_merged = channel_bursts(events_no_merge, 150.0, channel=3, min_events_burst=5, core_iei_ms=100.0)
    assert not_merged == []

    # Two-threshold rule, two connecting gaps below IEIth (139ms each,
    # both < 150ms): three 100ms-cores (5, 1, and 5 events) each extend
    # to the full sub-threshold run and so stay merged into a single
    # 11-event burst, not just across the first gap.
    events_two_gap_merge = [0.0, 0.02, 0.04, 0.06, 0.08, 0.219, 0.358, 0.378, 0.398, 0.418, 0.438]
    merged_two_gap = channel_bursts(events_two_gap_merge, 150.0, channel=4, min_events_burst=5, core_iei_ms=100.0)
    assert len(merged_two_gap) == 1
    assert merged_two_gap[0].n_events == 11
    assert merged_two_gap[0].t_start == pytest.approx(0.0)
    assert merged_two_gap[0].t_end == pytest.approx(0.438)


def test_logiei_exclusion_triggers() -> None:
    """Verify a channel is excluded (counted, never given a fallback
    threshold) when void < 0.70 or IEIth_c > 1000 ms in the REST
    calibration phase, and that a clean bimodal channel is eligible.
    """

    def _events_from_intervals(intervals_ms: np.ndarray) -> list[float]:
        return (np.cumsum(np.concatenate([[0.0], intervals_ms])) / 1000.0).tolist()

    # Eligible channel: clean, well-separated bimodal REST distribution.
    good = _events_from_intervals(np.array([10**0.7] * 30 + [10**2.48] * 25))

    # Excluded (void < 0.70): moderate, contiguous density fills the whole
    # gap between the two peaks -> the void never reaches 0.70 for any
    # candidate peak pair, so no threshold is found at all.
    shallow_intervals = [10**0.7] * 30
    shallow_intervals += [10 ** round(c, 2) for c in np.arange(0.8, 1.35, 0.1) for _ in range(10)]
    shallow_intervals += [10**1.4] * 25
    shallow = _events_from_intervals(np.array(shallow_intervals))

    # Excluded (IEIth_c > 1000 ms): a clean peak at 50 ms, a long, slowly
    # decaying (but never fully empty until > 2000 ms) shoulder, then a far
    # peak at 20000 ms. The void search only crosses 0.70 once it reaches
    # the empty stretch beyond 1000 ms.
    far_intervals = [10**1.7] * 30
    far_intervals += [
        10 ** round(c, 2) for i, c in enumerate(np.arange(1.8, 3.31, 0.1)) for _ in range(max(1, 20 - i))
    ]
    far_intervals += [10**4.3] * 25
    far = _events_from_intervals(np.array(far_intervals))

    ieith_c, void_c, eligible = logiei_thresholds(
        {0: good, 1: shallow, 2: far},
        **_LOGIEI_KWARGS,
    )

    assert eligible == {0}
    assert 1 not in eligible and 2 not in eligible
    # channel 1: no threshold found at all -> reported as excluded.
    assert ieith_c[1] == float("inf")
    # channel 2: a threshold was found, but it exceeds the 1000ms exclusion trigger.
    assert ieith_c[2] > 1000.0
    assert void_c[2] >= 0.70


def test_neural_na_rules() -> None:
    """Three NA cases, all NA, never 0:
    1. n_eligible < 12 (primary) or < 5 (sensitivity) -> burst_rate and
       burst_participation are NA.
    2. B == 0 with n_eligible >= the spatial threshold in use ->
       burst_rate = 0 (a legitimate measurement) but
       burst_participation = NA (mean over zero bursts: undefined).
    3. The REST-phase logIBeIH does not yield a valid threshold ->
       the session's network-burst metrics are NA with a reported reason.
    """
    some_bursts = [NetworkBurst(t_start=0.0, t_end=1.0, channels=frozenset({1, 2, 3}))]

    # Case 1: n_eligible below threshold -> NA regardless of bursts.
    assert burst_rate(some_bursts, 100.0, n_eligible=10, spatial_min=12) is None
    assert burst_participation(some_bursts, n_eligible=10, spatial_min=12) is None
    assert burst_rate(some_bursts, 100.0, n_eligible=3, spatial_min=5) is None
    assert burst_participation(some_bursts, n_eligible=3, spatial_min=5) is None

    # Case 2: B == 0 with n_eligible >= threshold -> burst_rate = 0 (legitimate),
    # burst_participation = NA.
    assert burst_rate([], 100.0, n_eligible=15, spatial_min=12) == 0.0
    assert burst_participation([], n_eligible=15, spatial_min=12) is None

    # Case 3: REST logIBeIH not estimable (bursts is None) -> NA regardless
    # of n_eligible, with no fallback.
    assert burst_rate(None, 100.0, n_eligible=20, spatial_min=12) is None
    assert burst_participation(None, n_eligible=20, spatial_min=12) is None


def test_fano_poisson_process_and_ddof() -> None:
    """On a synthetic Poisson process, verify F approx 1 within a stated
    tolerance. On a bin series with C_bar == 0, verify F is reported
    as NA. Verify ddof = 1 by comparing against a manually computed
    sample variance (bin_s = 1.0, complete bins only).
    """
    # ddof = 1, hand-computed: x=[1,2,3,4,5], mean=3, sum((x-3)^2)=10,
    # var = 10/(5-1) = 2.5, F = 2.5/3 = 0.833...
    F, C_bar, n_bin, zero_bin_fraction = fano([1, 2, 3, 4, 5], ddof=1)
    assert F == pytest.approx(2.5 / 3.0)
    assert C_bar == pytest.approx(3.0)
    assert n_bin == 5
    assert zero_bin_fraction == 0.0

    rng = np.random.default_rng(42)
    counts = rng.poisson(50, size=2000)
    F_poisson, C_bar_poisson, n_bin_poisson, zero_bin_fraction_poisson = fano(counts, ddof=1)
    assert F_poisson == pytest.approx(1.0, abs=0.1)
    assert C_bar_poisson == pytest.approx(50, abs=2)
    assert n_bin_poisson == 2000
    assert zero_bin_fraction_poisson == 0.0  # Poisson(50) never rolls a true zero here

    F_zero, C_bar_zero, n_bin_zero, zero_bin_fraction_zero = fano([0, 0, 0, 0], ddof=1)
    assert F_zero is None
    assert C_bar_zero == 0.0
    assert n_bin_zero == 4
    assert zero_bin_fraction_zero == 1.0

    # zero_bin_fraction is reported at both scales (design.yaml neural.fano.report_per_scale), not just
    # implicitly derivable from C_bar: a mixed series makes the two
    # diverge from either extreme.
    F_mixed, C_bar_mixed, n_bin_mixed, zero_bin_fraction_mixed = fano([0, 0, 4, 0], ddof=1)
    assert C_bar_mixed == 1.0
    assert n_bin_mixed == 4
    assert zero_bin_fraction_mixed == 0.75


def test_branching_ratio_known_m_and_poisson_case_d() -> None:
    """On a synthetic branching process with a known m (via subsampling),
    verify the mrestimator-based estimate m_hat falls within a stated
    tolerance of the true m. On a synthetic Poisson series, verify the
    validity-test policy assigns case D (poisson_compatible, m = 0
    assigned, not fit) per Wilting & Priesemann Suppl. Table 1. Verify
    tau is reported as NA whenever m_hat falls outside 0 < m < 1.
    """
    rng = np.random.default_rng(123)
    n, m_true, h = 30000, 0.85, 3.0
    activity = np.zeros(n)
    activity[0] = 5.0
    for t in range(1, n):
        prev = activity[t - 1]
        activity[t] = rng.binomial(int(prev), m_true) if prev > 0 else 0.0
        activity[t] += rng.poisson(h)

    result = branching_ratio(
        activity.tolist(), dt_ms=1.0, k_max=40, readout_fitfunc="exponential_offset", validity=_VALIDITY
    )
    assert result.m == pytest.approx(m_true, abs=0.02)
    # b is |A| of mrestimator's |A|*exp(-k/tau)+O model: the sign of popt[1]
    # is not identified, so b is never negative.
    assert result.b is not None and result.b >= 0.0

    # Pure Poisson (no correlation): r_k are all noise around 0 -> case D,
    # m = 0 assigned (not fit), tau NA. (Seed chosen so the exponential fit
    # doesn't spuriously edge out the linear one on raw SSR: the
    # case-B/case-D boundary at this noise level is sensitive to the exact
    # H_lin/H_offset construction.)
    rng_poisson = np.random.default_rng(26)
    poisson_activity = rng_poisson.poisson(5, size=30000).astype(float)
    result_poisson = branching_ratio(
        poisson_activity.tolist(), dt_ms=1.0, k_max=40, readout_fitfunc="exponential_offset", validity=_VALIDITY
    )
    assert result_poisson.case == "D"
    assert result_poisson.m == 0.0
    assert result_poisson.tau is None

    # tau NA outside 0 < m_hat < 1: construct directly (case A with m >= 1).
    out_of_range = BranchingResult(m=1.2, b=0.0, tau=None, case="A", rejected_tests=[])
    assert out_of_range.tau is None


def test_branching_tau_na_reason() -> None:
    """Every `branching_tau` NA gets a declared reason, as
    s05_stats._branching_case_reason's wording (`zero_variance_activity`,
    `case_not_a_or_d`-style) but for the tau-specific NA condition, which
    fires in one more case than the branching_m contrast's own reason:
    case A itself, when the fitted m_hat falls outside 0 < m_hat < 1."""
    tau_present = BranchingResult(m=0.8, b=0.01, tau=5.0, case="A", rejected_tests=[])
    assert branching_tau_na_reason(tau_present) is None

    not_estimable = BranchingResult(m=None, b=None, tau=None, case="not_estimable", rejected_tests=["zero_variance_activity"])
    assert branching_tau_na_reason(not_estimable) == "zero_variance_activity"

    case_b = BranchingResult(m=0.75, b=0.0, tau=None, case="B", rejected_tests=["H_offset"])
    assert branching_tau_na_reason(case_b) == "case_not_a"

    case_c = BranchingResult(m=0.6, b=0.0, tau=None, case="C", rejected_tests=["H_rbar_le0"])
    assert branching_tau_na_reason(case_c) == "case_not_a"

    case_d = BranchingResult(m=0.0, b=0.0, tau=None, case="D", rejected_tests=["H_rbar_le0", "H_q1_eq0"])
    assert branching_tau_na_reason(case_d) == "case_not_a"

    # Case A itself, but m_hat outside the open unit interval tau needs.
    out_of_range = BranchingResult(m=1.2, b=0.0, tau=None, case="A", rejected_tests=[])
    assert branching_tau_na_reason(out_of_range) == "m_hat_outside_unit_interval"


class _FakeFitResult:
    """Stands in for the result of `mre.fit`, so that the outcome of the
    three fits is chosen by the test instead of by mrestimator's convergence."""

    def __init__(self, *, tau: float | None, ssres: float | None) -> None:
        self.tau = tau
        self.ssres = ssres
        self.mre = float(np.exp(-1.0 / tau)) if tau else float("nan")
        self.popt = [tau, 0.1, 0.0]
        self.dt = 1.0
        self.fitfunc = lambda k, *popt: np.zeros_like(k, dtype=float)


def _branching_with_fake_fits(monkeypatch, *, tau: float | None, ssres: dict) -> BranchingResult:
    def fake_fit(rk, fitfunc):
        name = {s04_neural.mre.f_exponential: "exp", s04_neural.mre.f_exponential_offset: "off"}.get(fitfunc, "lin")
        return _FakeFitResult(tau=tau, ssres=ssres[name])

    monkeypatch.setattr(s04_neural.mre, "fit", fake_fit)
    activity = np.concatenate([np.zeros(20), np.ones(20)])  # nonzero variance
    return branching_ratio(
        activity.tolist(), dt_ms=1.0, k_max=10, readout_fitfunc="exponential_offset", validity=_VALIDITY
    )


def test_branching_ratio_unresolved_tau_is_not_estimable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tau missing or <= 0, with neither H_offset nor H_lin firing, leaves
    H_tau undecided: the phase is not estimable, with its reason, and the
    run goes on. H_tau is never set by default."""
    for tau in (None, -3.0):
        result = _branching_with_fake_fits(monkeypatch, tau=tau, ssres={"exp": 1.0, "off": 0.9, "lin": 2.0})
        assert (result.case, result.rejected_tests, result.m) == ("not_estimable", ["tau_unresolved"], None)
        assert branching_tau_na_reason(result) == "tau_unresolved"


def test_branching_ratio_unresolved_tau_is_case_b_when_h_lin_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    """H_lin alone puts the phase in case B, whatever tau."""
    result = _branching_with_fake_fits(monkeypatch, tau=-3.0, ssres={"exp": 1.0, "off": 0.9, "lin": 0.5})
    assert result.case == "B"
    assert "H_lin" in result.rejected_tests and "H_tau" not in result.rejected_tests


def test_branching_ratio_fit_not_converged_is_not_estimable(monkeypatch: pytest.MonkeyPatch) -> None:
    """mrestimator returns no ssres and tau = NaN when no fit converges."""
    result = _branching_with_fake_fits(monkeypatch, tau=float("nan"), ssres={"exp": None, "off": None, "lin": 1.0})
    assert (result.case, result.rejected_tests) == ("not_estimable", ["fit_not_converged"])


def _synthetic_branching_activity(rng: np.random.Generator, *, n: int, m_true: float, h: float) -> np.ndarray:
    """Same generative model as test_branching_ratio_known_m_and_poisson_case_d
    (subsampling branching process with immigration rate h), reused here
    to build multi-epoch synthetic activity for the epoch-diagnostics test."""
    activity = np.zeros(n)
    activity[0] = 5.0
    for t in range(1, n):
        prev = activity[t - 1]
        activity[t] = rng.binomial(int(prev), m_true) if prev > 0 else 0.0
        activity[t] += rng.poisson(h)
    return activity


def test_branching_ratio_persists_rk_curve_and_fit() -> None:
    """`BranchingResult.rk_steps`/`rk_coefficients`/`rk_fit_offset`, needed
    by Supplementary Fig. 1: the observed r_k curve and
    the exponential_offset fit evaluated at the same steps must be
    persisted on the result so their difference, the fit residual, is
    computable without calling `mrestimator` again.
    """
    rng = np.random.default_rng(7)
    activity = _synthetic_branching_activity(rng, n=20000, m_true=0.8, h=2.0)
    result = branching_ratio(
        activity.tolist(), dt_ms=1.0, k_max=40, readout_fitfunc="exponential_offset", validity=_VALIDITY
    )

    assert result.rk_steps.shape == (40,)
    assert result.rk_coefficients.shape == (40,)
    assert result.rk_fit_offset.shape == (40,)
    np.testing.assert_array_equal(result.rk_steps, np.arange(1, 41))
    # The fit should track the observed curve reasonably well on a clean
    # synthetic branching process (loose tolerance: this is a
    # persistence/plumbing check, not a fit-quality test).
    residual = result.rk_coefficients - result.rk_fit_offset
    assert np.abs(residual).mean() < 0.05


def test_branching_result_default_rk_fields_are_empty() -> None:
    """Directly constructed `BranchingResult`s need no rk_* fields: they
    default to empty arrays."""
    r = BranchingResult(m=0.8, b=0.01, tau=5.0, case="A", rejected_tests=[])
    assert r.rk_steps.shape == (0,)
    assert r.rk_coefficients.shape == (0,)
    assert r.rk_fit_offset.shape == (0,)


def test_epoch_bin_counts_shape_and_placement() -> None:
    """`_epoch_bin_counts` (the 9-epoch grid) must return `n_epochs`
    epochs of the same number of equal-length bins, and place events in
    the correct epoch and bin whatever the size of `t0`."""
    t0 = 123_456.789  # large, campaign-scale-looking origin, as on real data
    epoch_s, bin_s, n_epochs = 300.0, 50.0 / 1000.0, 9
    events = {
        0: [t0 + 0.01, t0 + 0.04],  # epoch 0, bin 0 (bin width is 0.05 s)
        1: [t0 + 300.0 + 0.01],  # epoch 1, bin 0
        2: [t0 + 2699.99],  # epoch 8, last bin
        3: [t0 + 2700.5],  # tail, beyond n_epochs*epoch_s: excluded
    }
    counts = _epoch_bin_counts(events, t0=t0, epoch_s=epoch_s, bin_s=bin_s, n_epochs=n_epochs)
    assert counts.shape == (9, 6000)
    assert counts[0, 0] == 2.0
    assert counts[1, 0] == 1.0
    assert counts[8, -1] == 1.0
    assert counts.sum() == 4.0  # the tail event is excluded, not dropped silently elsewhere


def test_branching_epoch_diagnostics_ts_sm_agree_on_clean_process() -> None:
    """On a well-behaved synthetic branching process split into 9 equal
    epochs, the trialseparated (ts) and stationarymean (sm)
    branching-ratio estimates should agree closely: mrestimator's own
    stated rationale for comparing the two methods ("if they agree,
    trials should be long enough")."""
    rng = np.random.default_rng(42)
    m_true = 0.9
    epochs = [_synthetic_branching_activity(rng, n=6000, m_true=m_true, h=1.0) for _ in range(9)]

    diag = branching_epoch_diagnostics(epochs, dt_ms=50.0, k_max=40)
    assert diag.rk_ts.shape == (40,)
    assert diag.rk_sm.shape == (40,)
    assert diag.m_ts is not None and diag.m_sm is not None
    assert diag.m_ts == pytest.approx(diag.m_sm, abs=0.05)
    assert diag.m_ts == pytest.approx(m_true, abs=0.1)


# Stimulation-blanking mask: blind_windows, observable_fraction,
# IEI censoring, Fano's fully-observable-bin filter, channel_bursts(blind=).


def test_blind_windows_retriggers_per_pulse_and_merges_overlaps() -> None:
    """[t, t+b_det_ms) per stimulus, union over all pulses
    (retriggered every pulse, not just at train onset)."""
    # 0.0 and 0.0015 are 1.5 ms apart -> their 2 ms windows overlap and
    # must merge; 0.010 is isolated.
    windows = blind_windows([0.0, 0.0015, 0.010], b_det_ms=2.0)
    assert windows == [(0.0, 0.0035), (0.010, 0.012)]


def test_blind_windows_empty() -> None:
    assert blind_windows([], b_det_ms=2.0) == []


def test_rest_blind_window_realignment_required_with_distinct_t0s() -> None:
    """G1's (and G2's) blind windows are computed in each phase's own
    absolute time. Applied to REST as they are, they land outside REST's
    interval whenever the phases have distinct t0s, leaving REST
    uncensored; hence three different t0 values here (G1, G2, REST all
    distinct): with two phases sharing a t0 the error would be invisible
    for that pair. Exercises both
    REST_like_G1 and REST_like_G2 independently: the two masks are never
    conflated, so code that realigns only G1 (or reuses G1's
    translation for G2) is caught here too.
    """
    g1_t0 = 1000.0
    g2_t0 = 7000.0  # distinct from both g1_t0 and rest_t0
    rest_t0 = 3000.0  # deliberately far from g1_t0/g2_t0: a real REST t0 never coincides with either
    b_det_ms = 2.0

    # One G1 stim 2.0s into G1's phase -> blind window [1002.0, 1002.002).
    blind_g1 = blind_windows([g1_t0 + 2.0], b_det_ms=b_det_ms)
    assert blind_g1 == [(1002.0, 1002.002)]

    # One G2 stim 5.0s into G2's phase -> blind window [7005.0, 7005.002).
    blind_g2 = blind_windows([g2_t0 + 5.0], b_det_ms=b_det_ms)
    assert blind_g2 == [(7005.0, 7005.002)]

    # REST inter-event gaps at the same relative offsets into REST's own
    # phase: 2.0s in (straddling rest_t0 + 2.0 = 3002.0, G1's offset) and
    # 5.0s in (straddling rest_t0 + 5.0 = 3005.0, G2's offset).
    rest_events_g1_side = np.array([3001.9995, 3002.0015])
    rest_events_g2_side = np.array([3004.9995, 3005.0015])

    # Without realignment: each phase's raw absolute-time window applied
    # to REST censors nothing: neither window is anywhere near REST's
    # ~3000s range, so the masked contrast would see an uncensored REST.
    assert not _iei_censored_mask(rest_events_g1_side, blind=blind_g1).any()
    assert not _iei_censored_mask(rest_events_g2_side, blind=blind_g2).any()

    # Realignment (design.yaml mask.rest_window_realignment): translate to
    # phase-relative time (subtract the source phase's own t0), then
    # re-anchor on REST's t0, before censoring REST with it, independently
    # for each side, since REST_like_G1 and REST_like_G2 must never share
    # or average a translation.
    blind_g1_on_rest = [(s - g1_t0 + rest_t0, e - g1_t0 + rest_t0) for s, e in blind_g1]
    blind_g2_on_rest = [(s - g2_t0 + rest_t0, e - g2_t0 + rest_t0) for s, e in blind_g2]
    assert blind_g1_on_rest == [(3002.0, 3002.002)]
    assert blind_g2_on_rest[0][0] == pytest.approx(3005.0)
    assert blind_g2_on_rest[0][1] == pytest.approx(3005.002)

    assert _iei_censored_mask(rest_events_g1_side, blind=blind_g1_on_rest).all()
    assert _iei_censored_mask(rest_events_g2_side, blind=blind_g2_on_rest).all()

    # Cross-check: G1's realigned window must not also censor G2's side of
    # REST (and vice versa): the two masks stay distinct, rather than one
    # translation covering both.
    assert not _iei_censored_mask(rest_events_g2_side, blind=blind_g1_on_rest).any()
    assert not _iei_censored_mask(rest_events_g1_side, blind=blind_g2_on_rest).any()


def test_observable_fraction_matches_design_definition() -> None:
    """design.yaml mask.observable_fraction_def: 1 - union(blind)/T_valid,
    scalar per phase, clipped to [t0, t1]."""
    windows = [(1.0, 1.002), (5.0, 5.002)]  # 4 ms total blind, out of 10 s
    frac = observable_fraction(windows, t0=0.0, t1=10.0)
    assert frac == pytest.approx(1.0 - 0.004 / 10.0)


def test_observable_fraction_clips_windows_to_phase_bounds() -> None:
    windows = [(-1.0, 1.0)]  # starts before t0
    frac = observable_fraction(windows, t0=0.0, t1=10.0)
    assert frac == pytest.approx(1.0 - 1.0 / 10.0)


def test_iei_censored_mask_flags_gaps_crossing_a_blind_window() -> None:
    ts = np.array([0.0, 1.0, 2.0, 3.0])  # 3 gaps: (0,1) (1,2) (2,3)
    blind = [(1.5, 1.6)]  # only the middle gap (1,2) is crossed
    mask = _iei_censored_mask(ts, blind=blind)
    assert list(mask) == [False, True, False]


def test_iei_censored_mask_no_blind_windows() -> None:
    ts = np.array([0.0, 1.0, 2.0])
    assert list(_iei_censored_mask(ts, blind=[])) == [False, False]


def test_channel_bursts_censored_gap_neither_joins_nor_extends() -> None:
    """A censored IEI is excluded from run formation: it must not join
    two otherwise-qualifying sides into one burst, nor be treated as a
    hard boundary that "shortens" anything beyond not joining."""
    # Two clean 5-event runs (IEI = 10 ms << IEIth = 50 ms) separated by
    # a gap that would also qualify (10 ms) if not censored.
    ts = np.arange(10) * 0.010  # 10 events, all 10ms apart: 0.00, 0.01, ..., 0.09
    uncensored = channel_bursts(ts.tolist(), IEIth=50.0, min_events_burst=5, core_iei_ms=100.0)
    assert len(uncensored) == 1
    assert uncensored[0].n_events == 10

    # Censor the middle gap (between event 4 and event 5, index 4 in the
    # 9-length IEI array): it must split into two 5-event bursts, not one
    # 10-event burst and not zero bursts.
    blind = [(ts[4] + 0.001, ts[4] + 0.005)]  # inside gap (ts[4], ts[5])
    censored = channel_bursts(ts.tolist(), IEIth=50.0, min_events_burst=5, core_iei_ms=100.0, blind=blind)
    assert len(censored) == 2
    assert [b.n_events for b in censored] == [5, 5]


def test_channel_bursts_blind_none_matches_unmasked_behaviour() -> None:
    """blind=None must reproduce the exact primary (unmasked) result: the
    mask is opt-in."""
    ts = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
    a = channel_bursts(ts, IEIth=50.0, min_events_burst=5, core_iei_ms=100.0)
    b = channel_bursts(ts, IEIth=50.0, min_events_burst=5, core_iei_ms=100.0, blind=None)
    assert a == b


def test_bin_fully_observable_mask_excludes_any_touched_bin() -> None:
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])  # 4 bins
    # bin 1 ([1,2)) holds a whole blind window. Bin 2 ([2,3)) is only
    # partially touched at its end (window ends exactly at bin 3's start,
    # so bin 3 itself is untouched): both touched bins are excluded.
    blind = [(1.2, 1.4), (2.9, 3.0)]
    mask = _bin_fully_observable_mask(edges, blind)
    assert list(mask) == [True, False, False, True]


def test_bin_fully_observable_mask_no_blind_windows() -> None:
    edges = np.array([0.0, 1.0, 2.0])
    assert list(_bin_fully_observable_mask(edges, [])) == [True, True]


def test_translate_blind_windows_realigns_rest_regardless_of_absolute_t0() -> None:
    """design.yaml `mask.rest_window_realignment`, with three different t0
    values: G1's blind windows, translated onto REST via
    `_translate_blind_windows`, must censor REST identically no matter
    what absolute t0 G1/REST happen to start at: only their relative
    offset from each other matters. Applying G1's windows to REST in
    G1's own absolute time would instead land them
    outside REST's interval for at least one of the three t0 pairs
    below, censoring nothing.
    """
    relative_g1_stims = [10.0, 50.5, 200.0]
    b_det_ms = 2.0
    relative_rest_events = np.array(
        [0.0, 9.0, 10.0005, 10.0015, 50.0, 50.5008, 120.0, 199.999, 200.0018, 260.0]
    )

    t0_pairs = [(0.0, 0.0), (137.5, 900.25), (5000.0, 12345.75)]

    censored_by_pair = []
    translated_relative_by_pair = []
    for g1_t0, rest_t0 in t0_pairs:
        absolute_g1_stims = [t + g1_t0 for t in relative_g1_stims]
        blind_g1 = blind_windows(absolute_g1_stims, b_det_ms=b_det_ms)

        translated = _translate_blind_windows(blind_g1, from_t0=g1_t0, to_t0=rest_t0)
        translated_relative_by_pair.append([(s - rest_t0, e - rest_t0) for s, e in translated])

        absolute_rest_events = np.sort(relative_rest_events + rest_t0)
        censored = _iei_censored_mask(absolute_rest_events, blind=translated)
        censored_by_pair.append(censored)

    # The translated windows, expressed relative to REST's own t0, are
    # the same regardless of the absolute t0 pair chosen: a pure shift.
    reference = np.array(translated_relative_by_pair[0])
    for translated_relative in translated_relative_by_pair[1:]:
        assert np.allclose(np.array(translated_relative), reference)

    # The resulting IEI-censoring outcome on REST is therefore identical
    # across all three t0 pairs too.
    for censored in censored_by_pair[1:]:
        assert list(censored) == list(censored_by_pair[0])
    # And it censors something: the third
    # and fourth relative REST events straddle G1's first translated
    # window, and the sixth/seventh straddle its second.
    assert any(censored_by_pair[0])


# Network burst overlap check


def test_network_bursts_overlap_raises() -> None:
    """Two overlapping network bursts raise `NetworkBurstOverlapError`: a
    long channel burst near the end of one group can extend past the next
    group's onset. The overlap must stop the pipeline, never be merged or
    reprioritized."""
    bursts = {
        1: [ChannelBurst(channel=1, t_start=0.0, t_end=2.0, n_events=10)],  # extends past group 2's onset
        2: [ChannelBurst(channel=2, t_start=0.1, t_end=0.3, n_events=5)],
        3: [ChannelBurst(channel=3, t_start=1.0, t_end=1.2, n_events=5)],
        4: [ChannelBurst(channel=4, t_start=1.05, t_end=1.3, n_events=5)],
    }
    with pytest.raises(NetworkBurstOverlapError, match="overlap"):
        network_bursts(bursts, IBeIth_ms=500.0, spatial_min_channels=2)


def test_network_bursts_no_overlap_does_not_raise() -> None:
    bursts = {
        1: [ChannelBurst(channel=1, t_start=0.0, t_end=0.3, n_events=10)],
        2: [ChannelBurst(channel=2, t_start=0.1, t_end=0.3, n_events=5)],
        3: [ChannelBurst(channel=3, t_start=1.0, t_end=1.2, n_events=5)],
        4: [ChannelBurst(channel=4, t_start=1.05, t_end=1.3, n_events=5)],
    }
    network = network_bursts(bursts, IBeIth_ms=500.0, spatial_min_channels=2)
    assert len(network) == 2


# main(): explicit electrode IDs, and no session or phase dropped. Run on
# files, since both rules live in main()'s own loops, not in a helper.


def test_main_channel_62_counted_and_zero_event_phase_not_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Electrode 62 (in design.yaml `measuring_ids`, but not in
    `range(59)` = 0..58) enters `event_rate`, and a session whose REST
    phase has no neural event does not vanish, nor do its G1 and G2."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setattr(s04_neural, "_DEFAULT_OUTPUT_DIR", output_dir)
    # The manifest and code-hash guards have their own tests. The
    # manifest of this test has no analysis_code_hash/config_sha256
    # columns.
    monkeypatch.setattr(s04_neural, "_assert_manifest_matches_running_code", lambda manifest: None)
    monkeypatch.setattr(s04_neural, "_assert_config_sha256_matches_running_design", lambda manifest: None)

    folder_utc = "2026-04-02_20-32-23.028+00-00"
    base = {"folder_utc": folder_utc, "measure_id": "pong_777", "physical_execution_id": "exec-A"}

    manifest = pd.DataFrame(
        [
            {**base, "phase": "G1", "phase_ordinal": 0},
            {**base, "phase": "REST", "phase_ordinal": 1},
            {**base, "phase": "G2", "phase_ordinal": 2},
        ]
    )
    manifest.to_parquet(output_dir / "manifest.parquet", index=False)

    # G1/G2: a synthetic branching process (same recipe as
    # test_branching_ratio_known_m_and_poisson_case_d) on channel 62
    # (the electrode a range() would drop), binned at 50 ms and converted
    # back to event timestamps. This keeps the branching-ratio fit
    # non-degenerate over the full fixed 2700 s window (T_valid is
    # always design.yaml's analysis_window_s, so a fixture
    # with only a handful of events spread over 2700 s starves
    # mrestimator's fit / a plain low-rate Poisson process leaves tau
    # unresolved often enough to be flaky). A couple of fixed events on
    # channels 1/2 give multi-channel coverage. REST stays
    # empty, and G1 and G2 must not be dropped with it.
    analysis_window_s = 2700.0
    bin_s = 0.05
    n_bins = int(analysis_window_s / bin_s)

    def _synthetic_branching_counts(seed: int, m_true: float = 0.5, h: float = 0.6) -> np.ndarray:
        r = np.random.default_rng(seed)
        counts = np.zeros(n_bins)
        counts[0] = 5.0
        for t in range(1, n_bins):
            prev = counts[t - 1]
            counts[t] = r.binomial(int(prev), m_true) if prev > 0 else 0.0
            counts[t] += r.poisson(h)
        return counts

    def _counts_to_timestamps(counts: np.ndarray, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        idx = np.repeat(np.arange(len(counts)), counts.astype(int))
        return idx * bin_s + r.uniform(0.0, bin_s, size=len(idx))

    g1_ch62 = _counts_to_timestamps(_synthetic_branching_counts(seed=1), seed=101)
    g2_ch62 = _counts_to_timestamps(_synthetic_branching_counts(seed=2), seed=102)
    events = pd.DataFrame(
        [
            {**base, "phase": "G1", "phase_ordinal": 0, "timestamp_s": 1.0, "channel": 1},
            {**base, "phase": "G1", "phase_ordinal": 0, "timestamp_s": 2.0, "channel": 2},
            *(
                {**base, "phase": "G1", "phase_ordinal": 0, "timestamp_s": float(t), "channel": 62}
                for t in g1_ch62
            ),
            {**base, "phase": "G2", "phase_ordinal": 2, "timestamp_s": 1.0, "channel": 1},
            *(
                {**base, "phase": "G2", "phase_ordinal": 2, "timestamp_s": float(t), "channel": 62}
                for t in g2_ch62
            ),
        ]
    )
    events.to_parquet(output_dir / "events.parquet", index=False)

    ticks = pd.DataFrame(
        [
            {**base, "phase": phase, "phase_ordinal": idx, "timestamp_s": t}
            for phase, idx in (("G1", 0), ("REST", 1), ("G2", 2))
            for t in (0.0, 1.0, analysis_window_s + 5.0)
        ]
    )
    ticks.to_parquet(output_dir / "ticks.parquet", index=False)

    # One G1 stim -> a masked sensitivity is computed for this session
    # (all three phases present), which exercises the REST realignment
    # end to end and the censored-count columns it writes.
    stims = pd.DataFrame([{**base, "phase": "G1", "phase_ordinal": 0, "timestamp_s": 1.5}])
    stims.to_parquet(output_dir / "stims.parquet", index=False)

    long_df = pd.DataFrame(
        columns=[
            "folder_utc", "measure_id", "phase", "phase_ordinal", "physical_execution_id",
            "window", "metric", "value", "n_rally",
        ]
    )
    long_df.to_csv(output_dir / "long.csv", index=False)

    # Minimal session_meta.json for load_electrode_role_map:
    # one entry per phase file, path parent = folder_utc (the real
    # convention, s01's own _folder_utc_from_path).
    session_meta = {
        f"/data/{folder_utc}/{phase}.h5": {
            "attrs": {"application": {"up_electrodes": [], "down_electrodes": [], "sensory_electrodes": []}}
        }
        for phase in ("G1", "REST", "G2")
    }
    (output_dir / "session_meta.json").write_text(json.dumps(session_meta), encoding="utf-8")

    s04_neural.main()

    long_out = pd.read_csv(output_dir / "long.csv")
    written = long_out[long_out["window"] == "full"]

    # None of the three phases vanished: every metric row exists for
    # G1, REST and G2 alike.
    for metric in ("burst_rate", "burst_participation", "fano", "event_rate", "branching_m"):
        phases_present = set(written.loc[written["metric"] == metric, "phase"])
        assert phases_present == {"G1", "REST", "G2"}, f"{metric}: {phases_present}"

    # Electrode 62's events count in event_rate (a `range(59)` would drop
    # them). T_valid is the fixed design.yaml `windows.analysis_window_s`
    # (2700 s), never a per-fixture `phase_duration_s`.
    n_g1_events = 2 + len(g1_ch62)
    er_g1 = written.loc[(written["phase"] == "G1") & (written["metric"] == "event_rate"), "value"].item()
    assert er_g1 == pytest.approx(n_g1_events / (59 * 2700.0))
    assert (written["T_valid_s"] == 2700.0).all()

    # The censoring counts of the masked sensitivity exist for this session
    # (a G1 stim and all three phases present), whether or not any
    # electrode is eligible in this minimal fixture.
    masked = pd.read_csv(output_dir / "diagnostics" / "neural_masked.csv")
    row = masked[masked["folder_utc"] == folder_utc].iloc[0]
    for col in (
        "n_iei_censored_G1", "n_iei_censored_G2",
        "n_iei_censored_REST_like_G1", "n_iei_censored_REST_like_G2",
        "n_fano_bins_excluded_G1", "n_fano_bins_total_G1",
        "n_fano_bins_excluded_REST_like_G1", "n_fano_bins_total_REST_like_G1",
    ):
        assert col in masked.columns and pd.notna(row[col]), col
    # The G1 bin covering the stim's blind window is excluded from Fano.
    assert row["n_fano_bins_excluded_G1"] >= 1
    assert row["n_fano_bins_total_G1"] > 0

    # diagnostics/observability.csv, long format: 4
    # mask_sources (G1, G2, REST_like_G1, REST_like_G2) x 2 bin_ms (1000,
    # 250) = 8 rows for this session, never fewer (no averaging across
    # REST's two masks).
    observability = pd.read_csv(output_dir / "diagnostics" / "observability.csv")
    assert list(observability.columns) == [
        "session_id", "phase", "mask_source", "estimator", "bin_ms",
        "observable_fraction", "estimator_support",
    ]
    session_obs = observability[observability["session_id"] == folder_utc]
    assert len(session_obs) == 8
    assert set(session_obs["mask_source"]) == {"G1", "G2", "REST_like_G1", "REST_like_G2"}
    assert set(session_obs.loc[session_obs["mask_source"].str.startswith("REST"), "phase"]) == {"REST"}
    assert set(session_obs["bin_ms"]) == {1000, 250}
    # REST's two masks are distinct rows, never averaged together:
    # exactly 2 rows for REST_like_G1 (one per bin_ms), not 1 combined.
    assert len(session_obs[session_obs["mask_source"] == "REST_like_G1"]) == 2
    assert len(session_obs[session_obs["mask_source"] == "REST_like_G2"]) == 2
    # observable_fraction (time) and estimator_support (bins used/total)
    # are different numbers for the masked G1 row.
    g1_row_1000 = session_obs[(session_obs["mask_source"] == "G1") & (session_obs["bin_ms"] == 1000)].iloc[0]
    assert g1_row_1000["estimator_support"] != g1_row_1000["observable_fraction"]

    # neural_logiei_distributions.csv
    # must have one row per (session, measuring channel) even when a
    # channel (or, as here, the entire REST phase) has zero REST
    # events: a channel absent from `rest_events.groupby("channel")`
    # still gets its row. With REST empty for this session, rows built
    # from that groupby alone would be 0 here instead of 59.
    design = yaml.safe_load(s04_neural._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    measuring_ids = design["neural"]["channels"]["measuring_ids"]
    logiei = pd.read_csv(output_dir / "diagnostics" / "neural_logiei_distributions.csv")
    session_logiei = logiei[logiei["folder_utc"] == folder_utc]
    assert len(session_logiei) == 59
    assert set(session_logiei["channel"]) == set(measuring_ids)
    # Every channel had zero REST events -> logiei_thresholds()'s own
    # len(ts) < 2 branch: unresolvable threshold, not eligible.
    assert (session_logiei["IEIth_ms"] == np.inf).all()
    assert session_logiei["void"].isna().all()
    assert not session_logiei["eligible"].any()


# Electrode roles relative to the assigned wiring: load_electrode_role_map, assemble_electrode_role_rates,
# electrode_role_summary.


def _identity(folder: str, phase: str, measure_id: str) -> dict:
    return {
        "folder_utc": folder,
        "measure_id": measure_id,
        "phase": phase,
        "phase_ordinal": {"G1": 0, "REST": 1, "G2": 2}[phase],
        "physical_execution_id": f"exec_{folder}_{phase}",
    }


def _write_session_meta(tmp_path: Path, entries: dict[str, dict]) -> Path:
    path = tmp_path / "session_meta.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_load_electrode_role_map_classifies_and_derives_folder_from_path(tmp_path: Path) -> None:
    # Two sessions, different electrode maps: the map is read per file,
    # never assumed constant (pong_001 assay exception).
    entries = {
        str(tmp_path / "2026-03-28_17-46-32.946+00-00" / "game1.h5"): {
            "attrs": {"application": {"up_electrodes": [1, 2], "down_electrodes": [3, 4], "sensory_electrodes": [8, 9]}}
        },
        str(tmp_path / "2026-03-30_16-15-17.205+00-00" / "game1.h5"): {
            "attrs": {"application": {"up_electrodes": [5], "down_electrodes": [6], "sensory_electrodes": [8]}}
        },
    }
    meta_path = _write_session_meta(tmp_path, entries)

    role_map = load_electrode_role_map(meta_path, measuring_ids=[1, 2, 3, 4, 5, 6, 8, 9, 10])

    assert set(role_map) == {"2026-03-28_17-46-32.946+00-00", "2026-03-30_16-15-17.205+00-00"}
    m1 = role_map["2026-03-28_17-46-32.946+00-00"]
    assert m1[1] == "motor_up" and m1[2] == "motor_up"
    assert m1[3] == "motor_down" and m1[4] == "motor_down"
    assert m1[8] == "sensory" and m1[9] == "sensory"
    assert m1[10] == "unassigned"
    m2 = role_map["2026-03-30_16-15-17.205+00-00"]
    assert m2[5] == "motor_up"
    assert m2[6] == "motor_down"
    assert m2[1] == "unassigned"  # channel 1 is motor_up in session 1 but unassigned here


def test_load_electrode_role_map_stops_on_an_electrode_in_two_lists(tmp_path: Path) -> None:
    """A channel in both the up and the down list has no role: the run
    stops instead of letting one list win."""
    entries = {
        str(tmp_path / "2026-01-01_00-00-00.000+00-00" / "f.h5"): {
            "attrs": {"application": {"up_electrodes": [1], "down_electrodes": [1], "sensory_electrodes": []}}
        }
    }
    meta_path = _write_session_meta(tmp_path, entries)
    with pytest.raises(ValueError, match="in two of the up, down and sensory lists"):
        load_electrode_role_map(meta_path, measuring_ids=[1])


def test_load_electrode_role_map_stops_when_the_files_of_a_session_differ(tmp_path: Path) -> None:
    """The three files of a session carry one map. A different map in one
    of them stops the run, instead of the last file read deciding."""
    folder = tmp_path / "2026-01-01_00-00-00.000+00-00"
    entries = {
        str(folder / "game1.h5"): {
            "attrs": {"application": {"up_electrodes": [1], "down_electrodes": [2], "sensory_electrodes": [3]}}
        },
        str(folder / "rest.h5"): {
            "attrs": {"application": {"up_electrodes": [2], "down_electrodes": [1], "sensory_electrodes": [3]}}
        },
    }
    meta_path = _write_session_meta(tmp_path, entries)
    with pytest.raises(ValueError, match="different electrode maps"):
        load_electrode_role_map(meta_path, measuring_ids=[1, 2, 3])


def test_load_electrode_role_map_requires_the_three_lists(tmp_path: Path) -> None:
    entries = {
        str(tmp_path / "2026-01-01_00-00-00.000+00-00" / "f.h5"): {
            "attrs": {"application": {"up_electrodes": [1], "down_electrodes": [2]}}
        }
    }
    meta_path = _write_session_meta(tmp_path, entries)
    with pytest.raises(KeyError, match="sensory_electrodes"):
        load_electrode_role_map(meta_path, measuring_ids=[1, 2])


def test_assemble_electrode_role_rates_includes_zero_event_and_silent_channels() -> None:
    identity = _identity("s1", "G1", "pong_001")
    events = pd.DataFrame(
        [
            {**identity, "timestamp_s": 1.0, "channel": 2},
            {**identity, "timestamp_s": 2.0, "channel": 2},
            {**identity, "timestamp_s": 3.0, "channel": 5},
        ]
    )
    role_map = {"s1": {2: "motor_up", 5: "sensory", 33: "unassigned"}}

    rates = assemble_electrode_role_rates(
        events, expected_identities=[identity], role_map=role_map,
        measuring_ids=[2, 5, 33], known_silent_ids=[33], T_valid_s=2700.0,
    )

    assert len(rates) == 3  # one row per measuring channel, even with zero events
    by_channel = rates.set_index("channel")
    assert by_channel.loc[2, "n_events"] == 2
    assert by_channel.loc[2, "role"] == "motor_up"
    assert by_channel.loc[2, "known_silent"] == False  # noqa: E712
    assert by_channel.loc[2, "share_of_phase_total"] == pytest.approx(2 / 3)
    assert by_channel.loc[2, "rate_hz"] == pytest.approx(2 / 2700.0)
    assert by_channel.loc[33, "n_events"] == 0
    assert by_channel.loc[33, "known_silent"] == True  # noqa: E712
    assert by_channel.loc[33, "share_of_phase_total"] == pytest.approx(0.0)  # 0/3, well-defined (total>0)


def test_assemble_electrode_role_rates_missing_identity_gets_zero_rows_not_dropped() -> None:
    identity = _identity("s1", "REST", "pong_001")
    empty_events = pd.DataFrame(columns=["folder_utc", "measure_id", "phase", "phase_ordinal", "physical_execution_id", "timestamp_s", "channel"])
    role_map = {"s1": {1: "motor_up", 2: "unassigned"}}

    rates = assemble_electrode_role_rates(
        empty_events, expected_identities=[identity], role_map=role_map,
        measuring_ids=[1, 2], known_silent_ids=[], T_valid_s=2700.0,
    )

    assert len(rates) == 2
    assert set(rates["n_events"]) == {0}
    assert list(rates["role"]) == ["motor_up", "unassigned"]
    assert rates["share_of_phase_total"].isna().all()  # 0/0: NaN, never 0


def test_assemble_electrode_role_rates_stops_on_a_session_without_a_map() -> None:
    """A session with no electrode map stops the run: its electrodes are
    never all called unassigned."""
    identity = _identity("s1", "REST", "pong_001")
    empty_events = pd.DataFrame(columns=["folder_utc", "measure_id", "phase", "phase_ordinal", "physical_execution_id", "timestamp_s", "channel"])
    with pytest.raises(KeyError, match="s1"):
        assemble_electrode_role_rates(
            empty_events, expected_identities=[identity], role_map={},
            measuring_ids=[1, 2], known_silent_ids=[], T_valid_s=2700.0,
        )


def test_electrode_role_summary_shares_and_array_wide_rate() -> None:
    identity = _identity("s1", "G1", "pong_001")
    role_rates = pd.DataFrame(
        [
            {**identity, "channel": 1, "role": "motor_up", "known_silent": False, "n_events": 6, "T_valid_s": 2700.0},
            {**identity, "channel": 2, "role": "motor_down", "known_silent": False, "n_events": 3, "T_valid_s": 2700.0},
            {**identity, "channel": 8, "role": "sensory", "known_silent": False, "n_events": 1, "T_valid_s": 2700.0},
            {**identity, "channel": 20, "role": "unassigned", "known_silent": False, "n_events": 0, "T_valid_s": 2700.0},
        ]
    )

    summary = electrode_role_summary(role_rates, nominal_denominator=59)

    row = summary.iloc[0]
    assert row["n_events_total"] == 10
    assert row["motor_share"] == pytest.approx(9 / 10)
    assert row["sensory_share"] == pytest.approx(1 / 10)
    assert row["unassigned_share"] == pytest.approx(0.0)
    assert row["array_wide_rate_hz"] == pytest.approx((10 / 59) / 2700.0)


def test_branching_ratio_readout_fitfunc_without_m_raises() -> None:
    """design.yaml `neural.branching.readout_fitfunc`: m can be read only
    from an exponential fit; any other name stops."""
    activity = np.random.default_rng(0).poisson(3.0, size=2000).astype(float)
    for name in ("linear", "exp_offset", ""):
        with pytest.raises(ValueError, match="readout_fitfunc"):
            branching_ratio(activity.tolist(), dt_ms=1.0, k_max=10, readout_fitfunc=name, validity=_VALIDITY)


def test_branching_epoch_diagnostics_with_one_silent_epoch_is_none() -> None:
    """trialseparated divides by each epoch's variance: one silent epoch
    gives no diagnostic."""
    rng = np.random.default_rng(0)
    epochs = [rng.poisson(3.0, 600).astype(float) for _ in range(9)]
    epochs[4] = np.zeros(600)
    assert s04_neural.branching_epoch_diagnostics(epochs, dt_ms=50.0, k_max=40) is None


def test_main_writes_na_epoch_columns_when_one_epoch_is_silent(tmp_path, monkeypatch) -> None:
    """End to end on one synthetic session with no event in the last 300 s
    of each phase: main() completes, the full-phase r_k curve is written,
    and the epoch columns are NA."""
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(s04_neural, "_DEFAULT_OUTPUT_DIR", out)
    monkeypatch.setattr(s04_neural, "_assert_manifest_matches_running_code", lambda manifest: None)
    monkeypatch.setattr(s04_neural, "_assert_config_sha256_matches_running_design", lambda manifest: None)
    folder = "2026-01-01_00-00-00.000+00-00"
    base = {"folder_utc": folder, "measure_id": "pong_901", "physical_execution_id": folder}
    phases = [("G1", 0), ("REST", 1), ("G2", 2)]
    bin_s = 0.05

    def branching_counts(seed: int, n_bins: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        counts = np.zeros(n_bins)
        counts[0] = 5.0
        for k in range(1, n_bins):
            counts[k] = (r.binomial(int(counts[k - 1]), 0.5) if counts[k - 1] > 0 else 0.0) + r.poisson(0.6)
        return counts

    events = []
    for phase, ordinal in phases:
        counts = branching_counts(10 + ordinal, int(2400 / bin_s))
        idx = np.repeat(np.arange(len(counts)), counts.astype(int))
        times = idx * bin_s + np.random.default_rng(100 + ordinal).uniform(0.0, bin_s, size=len(idx))
        events += [{**base, "phase": phase, "phase_ordinal": ordinal, "timestamp_s": float(t), "channel": 62} for t in times]
    pd.DataFrame([{**base, "phase": p, "phase_ordinal": i} for p, i in phases]).to_parquet(out / "manifest.parquet")
    pd.DataFrame(events).to_parquet(out / "events.parquet")
    pd.DataFrame([{**base, "phase": p, "phase_ordinal": i, "timestamp_s": t} for p, i in phases for t in (0.0, 2705.0)]).to_parquet(out / "ticks.parquet")
    pd.DataFrame([{**base, "phase": "G1", "phase_ordinal": 0, "timestamp_s": 1.5}]).to_parquet(out / "stims.parquet")
    pd.DataFrame(columns=["folder_utc", "phase", "window", "metric", "value", "na_reason"]).to_csv(out / "long.csv", index=False)
    roles = {"up_electrodes": [], "down_electrodes": [], "sensory_electrodes": []}
    (out / "session_meta.json").write_text(json.dumps({f"{folder}/{p}.h5": {"attrs": {"application": roles}} for p, _ in phases}))

    s04_neural.main()

    curves = pd.read_csv(out / "diagnostics" / "neural_mr_rk_curves.csv")
    assert len(curves) > 0 and curves["rk_full"].notna().all()
    assert curves["rk_ts_epoch"].isna().all() and curves["rk_sm_epoch"].isna().all()
    coefficients = pd.read_csv(out / "diagnostics" / "neural_mr_coefficients.csv")
    assert coefficients["m_ts_epoch"].isna().all() and coefficients["m_sm_epoch"].isna().all()


@pytest.mark.parametrize(
    "path, value",
    [
        (("neural", "burst_logIEI", "smoothing", "method"), "rlowess"),
        (("neural", "burst_logIEI", "smoothing", "degree"), 2),
        (("neural", "burst_logIEI", "smoothing", "robust_iterations"), 1),
        (("neural", "burst_logIEI", "two_threshold_rule"), False),
        (("neural", "branching", "validity_tests_note5", "H_lin"), "SSR_lin <= SSR_exp"),
    ],
)
def test_main_stops_on_a_value_the_code_does_not_implement(tmp_path, monkeypatch, path, value) -> None:
    """The design.yaml keys of a rule that s04 implements one way only stop
    `main()` when they change, before any output is read."""
    design = yaml.safe_load(s04_neural._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    node = design
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    design_path = tmp_path / "design.yaml"
    design_path.write_text(yaml.safe_dump(design), encoding="utf-8")
    monkeypatch.setattr(s04_neural, "_DEFAULT_DESIGN_YAML_PATH", design_path)
    monkeypatch.setattr(s04_neural, "_DEFAULT_OUTPUT_DIR", tmp_path / "output")
    with pytest.raises(RuntimeError, match=path[-1]):
        s04_neural.main()


def test_main_refuses_a_long_csv_with_neural_rows(tmp_path, monkeypatch) -> None:
    """s04 appends to long.csv: a second run on the same output would write
    every neural row twice, so it stops."""
    out = tmp_path / "output"
    out.mkdir()
    keys = {"folder_utc": ["f"], "phase": ["G1"], "timestamp_s": [0.0]}
    for name in ("events", "manifest", "ticks", "stims"):
        pd.DataFrame(keys).to_parquet(out / f"{name}.parquet")
    pd.DataFrame({"metric": ["hit_miss", "burst_rate"], "value": [1.0, 2.0]}).to_csv(out / "long.csv", index=False)
    monkeypatch.setattr(s04_neural, "_DEFAULT_OUTPUT_DIR", out)
    monkeypatch.setattr(s04_neural, "_assert_manifest_matches_running_code", lambda manifest: None)
    monkeypatch.setattr(s04_neural, "_assert_config_sha256_matches_running_design", lambda manifest: None)
    with pytest.raises(RuntimeError, match="already holds the neural rows"):
        s04_neural.main()


def test_main_cuts_every_phase_to_the_analysis_window_and_realigns_the_rest_mask(tmp_path, monkeypatch) -> None:
    """End to end on one synthetic session whose phases run 300 s past the
    analysis window: event_rate counts only the spikes of [t0, t0 + 2700 s),
    and the blind windows of G1 and G2, moved onto REST's time base, censor
    part of REST (without the move they would fall outside REST)."""
    out = tmp_path / "output"
    (out / "diagnostics").mkdir(parents=True)
    design = yaml.safe_load(s04_neural._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    measuring_ids = design["neural"]["channels"]["measuring_ids"]
    window_s = float(design["windows"]["analysis_window_s"])
    folder = "2026-01-01_00-00-00.000+00-00"
    t0 = {"G1": 1000.0, "REST": 5000.0, "G2": 9000.0}
    identities = [
        {"folder_utc": folder, "measure_id": "pong_900", "phase": phase, "phase_ordinal": i, "physical_execution_id": folder}
        for i, phase in enumerate(t0)
    ]
    rng = np.random.default_rng(3)
    events, stims, ticks = [], [], []
    for identity in identities:
        start = t0[identity["phase"]]
        ticks += [{**identity, "timestamp_s": t} for t in (start, start + window_s + 300.0)]
        for channel in measuring_ids:
            for t in np.sort(rng.uniform(start, start + window_s + 300.0, 300)):
                events.append({**identity, "timestamp_s": float(t), "channel": channel})
        if identity["phase"] != "REST":
            stims += [{**identity, "timestamp_s": start + 5.0 + 10.0 * k} for k in range(299)]
    pd.DataFrame(identities).to_parquet(out / "manifest.parquet")
    pd.DataFrame(events).to_parquet(out / "events.parquet")
    pd.DataFrame(stims).to_parquet(out / "stims.parquet")
    pd.DataFrame(ticks).to_parquet(out / "ticks.parquet")
    roles = {"up_electrodes": [1, 2], "down_electrodes": [3, 5], "sensory_electrodes": [6, 8]}
    (out / "session_meta.json").write_text(json.dumps({f"{folder}/a.h5": {"attrs": {"application": roles}}}))
    pd.DataFrame(columns=["folder_utc", "phase", "window", "metric", "value", "na_reason"]).to_csv(out / "long.csv", index=False)
    monkeypatch.setattr(s04_neural, "_DEFAULT_OUTPUT_DIR", out)
    monkeypatch.setattr(s04_neural, "_assert_manifest_matches_running_code", lambda manifest: None)
    monkeypatch.setattr(s04_neural, "_assert_config_sha256_matches_running_design", lambda manifest: None)

    s04_neural.main()

    long_df = pd.read_csv(out / "long.csv")
    spikes = pd.DataFrame(events)
    for phase, start in t0.items():
        in_window = spikes[(spikes["phase"] == phase) & (spikes["timestamp_s"] < start + window_s)]
        rate = long_df[(long_df["phase"] == phase) & (long_df["metric"] == "event_rate")]["value"].item()
        assert rate == pytest.approx(len(in_window) / len(measuring_ids) / window_s)
    observability = pd.read_csv(out / "diagnostics" / "observability.csv")
    rest = observability[observability["phase"] == "REST"]
    assert len(rest) > 0 and (rest["observable_fraction"] < 1.0).all()
