"""Unit tests of s05_stats: the Pratt signed-rank test, Page's test, the
Hodges-Lehmann estimate and its interval by test inversion, the achieved
coverage, the interval/p-value invariant, the QC resolution, polarity, the
completeness fields and the masked rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

import cl1.s05_stats as s05_stats
from cl1.s05_stats import (
    CIInvariantError,
    HLInversionError,
    QCResolutionError,
    _check_analysis_sets,
    _check_qc_vector_matches_resolution,
    _exact_achievable_two_sided_p_values,
    _session_sets_from_resolution,
    _walsh_averages,
    assemble_results,
    behaviour_window_differences,
    check_ci_p_invariant,
    ci_coverage_diagnostics,
    did_contrast,
    hodges_lehmann_ci_scan,
    load_qc_resolution,
    page_test,
    wilcoxon_pratt,
)

_ROUND_DECIMALS = 12  # design.yaml stats.rank_tie_round_decimals
_CI_LEVEL = 0.95  # design.yaml stats.ci_level


def hodges_lehmann_ci(d, **kwargs):
    """(estimate_HL, ci95_lo, ci95_hi) of `hodges_lehmann_ci_scan`."""
    r = hodges_lehmann_ci_scan(d, ci_level=_CI_LEVEL, **kwargs)
    return r.estimate_HL, r.ci95_lo, r.ci95_hi


def test_wilcoxon_pratt_diverges_from_scipy() -> None:
    """On a constructed case containing zeros in the paired differences,
    verify wilcoxon_pratt disagrees with scipy.stats.wilcoxon: our
    convention ranks |d| over all n values (zeros included, midrank),
    then drops the zeros from the rank sum, and computes p by sign-flip
    permutation on the nonzero d's; scipy's default drops zeros before
    ranking. The test documents that ours is the declared convention.
    """
    d = [0.0, 1.0, -2.0, 3.0]

    ours = wilcoxon_pratt(
        d, "two-sided",
        round_decimals=_ROUND_DECIMALS,
    )
    # By hand: |d| ranked over all 4 -> ranks [1,2,3,4];
    # zero (rank 1) dropped from the sum; T+ = rank(1)+rank(3) = 2+4 = 6.
    assert ours["statistic_value"] == 6.0

    scipy_res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    # scipy drops the zero before ranking: |d|\{0} = [1,2,3] -> ranks
    # [1,2,3] on a different (n-1)-item basis entirely -> different
    # statistic. The two
    # p-values are computed over different null supports too and need
    # not agree in general, but for this small n they can coincide
    # numerically (0.75 == 0.75 here). The statistic is the
    # unambiguous witness of the convention divergence, not the p-value.
    assert ours["statistic_value"] != scipy_res.statistic


def test_page_no_ties_and_ties_convolution() -> None:
    """Without ties: verify L_s in {10, 11, 11, 13, 13, 14} (k = 3, all 6
    equiprobable session orderings) and E0 = 12*n by direct enumeration
    (there is no single `Var0 = 2*n`: that closed form assumes no ties,
    while E0 = 12n holds with or without ties by symmetry, so only E0 is
    reported). With ties:
    verify the midrank + exact-convolution p-value matches direct
    enumeration over the same small constructed case.
    """
    from itertools import permutations

    observed_Ls = []
    for g1, rest, g2 in permutations((1.0, 2.0, 3.0)):
        result = page_test({"G1": [g1], "REST": [rest], "G2": [g2]})
        assert result["E0"] == 12
        assert "Var0" not in result
        observed_Ls.append(result["statistic_value"])
    assert sorted(observed_Ls) == [10.0, 11.0, 11.0, 13.0, 13.0, 14.0]

    # The unique L=14 ordering (G1=2,REST=1,G2=3) is 1 of the 6 equally
    # likely session orderings -> p_raw for that session alone is 1/6.
    only_max = page_test({"G1": [2.0], "REST": [1.0], "G2": [3.0]})
    assert abs(only_max["p_raw"] - 1.0 / 6.0) < 1e-9
    # L=10 is the session minimum -> every ordering is >= it -> p_raw = 1.
    only_min = page_test({"G1": [2.0], "REST": [3.0], "G2": [1.0]})
    assert abs(only_min["p_raw"] - 1.0) < 1e-9

    # Two sessions, each with a tie, enumerated by hand under the same
    # "6 equally likely value-to-label orderings per session"
    # convolution the implementation uses:
    #   session 1 = (G1=1, REST=1, G2=2): L_s = 13.5 (w=1/3), 10.5 (1/3),
    #               12.0 (1/3)
    #   session 2 = (G1=2, REST=3, G2=3): the same {10.5,12.0,13.5}
    #               distribution by symmetry
    #   observed:   session 1 -> 13.5, session 2 -> 12.0 -> L_obs = 25.5
    #   convolution -> P(L_total >= 25.5) = P(27)+... = 3/9 = 1/3
    #   (worked out on doubled-integer support {21,24,27}+{21,24,27})
    tied = page_test({"G1": [1.0, 2.0], "REST": [1.0, 3.0], "G2": [2.0, 3.0]})
    assert abs(tied["statistic_value"] - 25.5) < 1e-9
    assert abs(tied["p_raw"] - 1.0 / 3.0) < 1e-9
    assert tied["E0"] == 24
    assert "Var0" not in tied  # untied 2*n (=4 here) would be wrong under ties


def test_hodges_lehmann_pseudomedian_not_median() -> None:
    """On a constructed asymmetric case, verify the Hodges-Lehmann
    estimate (the pseudomedian of the n(n+1)/2 Walsh averages) differs
    from the plain median of the paired differences. The two coincide
    only under symmetry, and the package must report the pseudomedian,
    never silently substitute the median.
    """
    d = [1.0, 2.0, 3.0, 11.0]
    hl, lo, hi = hodges_lehmann_ci(
        d, round_decimals=_ROUND_DECIMALS,
    )
    plain_median = float(np.median(d))

    assert plain_median == 2.5
    assert abs(hl - 2.75) < 1e-9  # median of the 10 sorted Walsh averages
    assert hl != plain_median
    assert lo <= hl <= hi


def test_wilcoxon_pratt_all_zero_gives_p_one() -> None:
    """m = 0 (every d is zero) needs no special case in the sign-flip
    formula: the single possible sign pattern trivially satisfies both
    the directional and two-sided extremeness conditions."""
    d = [0.0, 0.0, 0.0]
    result = wilcoxon_pratt(
        d, "two-sided",
        round_decimals=_ROUND_DECIMALS,
    )
    assert result["statistic_value"] == 0.0
    assert result["p_raw"] == 1.0
    assert result["n_nonzero"] == 0


def test_hodges_lehmann_ci_unbounded_when_acceptance_region_touches_grid_edge() -> None:
    """Unidentified extremes: with n=3 the exact two-sided p-value never drops below
    0.25, so every Walsh average is in the acceptance region at alpha=
    0.05: both CI bounds are unidentified within the finite Walsh grid
    and must be reported as -Inf/+Inf, never truncated to the grid's
    min/max (which would be the data range mislabelled as an
    interval)."""
    d = [1.0, 2.0, 3.0]
    hl, lo, hi = hodges_lehmann_ci(
        d, round_decimals=_ROUND_DECIMALS,
    )
    assert lo == float("-inf")
    assert hi == float("inf")
    assert lo <= hl <= hi


def test_hodges_lehmann_ci_brackets_estimate() -> None:
    d = [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 2.0, 3.0]
    hl, lo, hi = hodges_lehmann_ci(
        d, round_decimals=_ROUND_DECIMALS,
    )
    assert lo <= hl <= hi


# The interval by test inversion (a closed-form [W_(k+1), W_(M-k)] index
# is wrong under Pratt zeros and ties) with two constructed cases, the
# achieved coverage, and the 0-in-CI <=> p_raw>=alpha invariant.


def test_exact_achievable_two_sided_p_values_matches_n8_ladder() -> None:
    """For n=8 with no ties among |d|, the exact two-sided levels are
    0.0078, 0.0156, 0.0234, 0.0391, 0.0547, ... Nothing
    sits between 0.0391 and 0.0547, which is
    why a nominal 95% (alpha=0.05) test on n=8 is run
    at 3.91%, not 5%."""
    ranks_nz = np.arange(1.0, 9.0)  # ranks 1..8, no ties
    levels = _exact_achievable_two_sided_p_values(ranks_nz)
    first_six = levels[:6]
    expected = [0.0078125, 0.015625, 0.0234375, 0.0390625, 0.0546875, 0.078125]
    assert first_six == pytest.approx(expected, abs=1e-9)


def test_ci_coverage_diagnostics_n8_achieved_coverage_0_9609() -> None:
    """Achieved coverage: with the n=8 ladder above, the nearest achievable
    alpha below the nominal 0.05 is 0.0390625, so `achieved_coverage` is
    1 - 0.0390625 = 0.9609375, not 0.95."""
    d = [
        0.16975737794048404, 0.6701641422735066, 0.676233187583343, -5.13245964538816,
        7.195005530539135, 7.5819305135407165, 8.414759623327708, 9.291751165762092,
    ]
    diag = ci_coverage_diagnostics(d, round_decimals=_ROUND_DECIMALS, ci_level=0.95)
    assert diag["ci_method"] == "exact"
    assert diag["n_nonzero"] == 8
    assert diag["nearest_achievable_alpha"] == pytest.approx(0.0390625, abs=1e-9)
    assert diag["achieved_coverage"] == pytest.approx(0.9609375, abs=1e-9)


def test_ci_coverage_diagnostics_n3_never_rejects() -> None:
    """Where no achievable exact level is below alpha,
    `nearest_achievable_alpha` is 0.0 and `achieved_coverage` is 1.0,
    consistent with the (-Inf, +Inf) CI that `hodges_lehmann_ci` reports for
    the same d."""
    d = [1.0, 2.0, 3.0]  # same n=3 case as the -Inf/+Inf CI test above; min p=0.25
    diag = ci_coverage_diagnostics(d, round_decimals=_ROUND_DECIMALS, ci_level=0.95)
    assert diag["nearest_achievable_alpha"] == 0.0
    assert diag["achieved_coverage"] == 1.0


def test_ci_coverage_diagnostics_exact_for_n25() -> None:
    """The convolution null (`_signed_rank_pmf`) is exact for any m, so a
    row with n_nonzero=25 gets its exact ladder of achievable levels. The
    values below are the exact output on this fixture."""
    rng = np.random.default_rng(0)
    d = rng.normal(size=25).tolist()
    diag = ci_coverage_diagnostics(d, round_decimals=_ROUND_DECIMALS, ci_level=0.95)
    assert diag["ci_method"] == "exact"
    assert diag["nearest_achievable_alpha"] == pytest.approx(0.04826241731643677)
    assert diag["achieved_coverage"] == pytest.approx(0.9517375826835632)


def test_hodges_lehmann_ci_construction_case_p_in_target_range_contains_zero() -> None:
    """First constructed case: n=8 with a two-sided
    p_raw in (0.05, 0.06) must produce a CI that contains zero (the test
    must not reject, so 0 must be an accepted shift). The differences are
    concrete numbers, since T+/p_raw depend only on ranks+signs but the
    CI's exact numeric bounds depend on the real values too."""
    d = [
        0.16975737794048404, 0.6701641422735066, 0.676233187583343, -5.13245964538816,
        7.195005530539135, 7.5819305135407165, 8.414759623327708, 9.291751165762092,
    ]
    wp = wilcoxon_pratt(
        d, "two-sided", round_decimals=_ROUND_DECIMALS,
    )
    assert wp["statistic_value"] == 32.0
    assert 0.05 < wp["p_raw"] < 0.06

    hl, lo, hi = hodges_lehmann_ci(
        d, round_decimals=_ROUND_DECIMALS,
    )
    assert lo <= 0.0 <= hi


def test_hodges_lehmann_ci_asymmetric_walsh_trim_with_pratt_zeros_and_ties() -> None:
    """Second constructed case: with Pratt zeros (two
    exact zeros) and a tie among the nonzero |d| values, the number of
    Walsh averages trimmed below the CI's lower bound must not equal the
    number trimmed above its upper bound, which shows
    that no single symmetric index k can produce this interval."""
    d = [0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    hl, lo, hi = hodges_lehmann_ci(
        d, round_decimals=_ROUND_DECIMALS,
    )
    walsh = _walsh_averages(np.asarray(d))
    trimmed_below = int((walsh < lo).sum())
    trimmed_above = int((walsh > hi).sum())
    assert trimmed_below != trimmed_above
    assert lo <= hl <= hi


# p(theta) is a step function of theta, constant on the open intervals
# between consecutive Walsh nodes and on the two outer rays. A scan of the
# M nodes only could stop the accepted region one node short of its edge
# (too narrow an interval) or reach a grid end without checking whether
# the answer is finite (a spuriously infinite interval). The scan of all
# 2M+1 cells changes no p_raw and no estimate_HL.


def test_hodges_lehmann_ci_scan_g2_longest_rally_hull_widens_to_open_interval_edges() -> None:
    """The real `intrarun:longest_rally:G2` d-vector
    (26 paired T2-T1 deltas, polarity +1, from
    `diagnostics/behaviour_window_differences.csv`) must hull to
    (-8.0, +0.5), not the node-only [-7.5, 0.0]:
    p(-8.0)=0.0475 < 0.05 < p(-7.75)=0.0514 (open-interval
    midpoint accepted even though the node just outside it is rejected),
    and symmetrically p(0.5)=0.0246 < 0.05 < p(0.25)=0.0506."""
    d = [
        29.0, -26.0, -5.0, 3.0, 1.0, -36.0, 0.0, -27.0, -4.0, -1.0, -1.0, 4.0,
        -1.0, -1.0, 0.0, -24.0, 2.0, -1.0, 1.0, -8.0, 2.0, 1.0, -12.0, -3.0, 0.0, -1.0,
    ]
    result = hodges_lehmann_ci_scan(
        d, round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL,
    )
    assert result.ci95_lo == pytest.approx(-8.0, abs=1e-9)
    assert result.ci95_hi == pytest.approx(0.5, abs=1e-9)
    assert result.bound_from_open_interval_lo is True
    assert result.bound_from_open_interval_hi is True

    # estimate_HL and p_raw, with n_nonzero=23 (three zero deltas), as in
    # results.csv.
    wp = wilcoxon_pratt(
        d, "two-sided", round_decimals=_ROUND_DECIMALS,
    )
    assert result.estimate_HL == pytest.approx(-1.5, abs=1e-9)
    assert wp["p_raw"] == pytest.approx(0.10667800903320312, abs=1e-9)


def test_hodges_lehmann_ci_scan_keeps_node_bounds_when_edge_is_a_node() -> None:
    """When the accepted region's edge lands exactly
    on a Walsh node on both sides (neither the node
    just inside nor the interval just outside changes the verdict), the
    bounds are the ones a scan of the nodes alone gives: searching the
    open intervals between nodes never moves a bound already identified
    at a node."""
    d = [-2.0, -4.0, 6.0, 4.0, 2.0, -1.0, 4.0]
    result = hodges_lehmann_ci_scan(
        d, round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL,
    )
    assert result.estimate_HL == pytest.approx(1.25, abs=1e-9)
    assert result.ci95_lo == pytest.approx(-2.5, abs=1e-9)
    assert result.ci95_hi == pytest.approx(5.0, abs=1e-9)
    assert result.bound_from_open_interval_lo is False
    assert result.bound_from_open_interval_hi is False


def test_hodges_lehmann_ci_scan_raises_on_noncontiguous_acceptance_region(monkeypatch) -> None:
    """A disconnected acceptance region
    (two separate accepted bands of theta, real sign-flip data never
    produces this, as the statistic is monotonic in theta, so it is
    forced here by patching the per-theta evaluator) must raise
    `HLInversionError` rather than silently picking one band."""

    def fake_p_at_theta(arr, theta, **kwargs):
        # Two disconnected accepted bands: [-1, 1] and [5, 7].
        return 1.0 if (-1.0 <= theta <= 1.0) or (5.0 <= theta <= 7.0) else 0.0

    monkeypatch.setattr(s05_stats, "_p_at_theta", fake_p_at_theta)
    d = [-1.0, 0.0, 1.0, 6.0]  # walsh averages span both bands with a gap between
    with pytest.raises(HLInversionError):
        hodges_lehmann_ci_scan(
            d, round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL,
        )


def test_hodges_lehmann_ci_scan_zero_in_ci_iff_p_accepts_on_real_corpus_shapes() -> None:
    """`0 in [ci95_lo, ci95_hi] <=> p_raw >= alpha`
    must hold under the full scan on
    each two-sided vector listed below, including the G2
    case where zero sits inside an open interval (0.0 is itself a node,
    p(0.0) is not separately special-cased) rather than coinciding with
    a tested node, which is the configuration a node-only check could
    not distinguish from a node-level
    accept."""
    vectors = [
        [1.0, 2.0, 3.0, 11.0],
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 2.0, 3.0],
        [0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        [-2.0, -4.0, 6.0, 4.0, 2.0, -1.0, 4.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [
            29.0, -26.0, -5.0, 3.0, 1.0, -36.0, 0.0, -27.0, -4.0, -1.0, -1.0, 4.0,
            -1.0, -1.0, 0.0, -24.0, 2.0, -1.0, 1.0, -8.0, 2.0, 1.0, -12.0, -3.0, 0.0, -1.0,
        ],
        # p = 0.042 and the lower bound is 0 from an open interval: 0 itself is rejected.
        [1.0, 3.0, 5.0, 4.0, 2.0, 7.0, 7.0, -4.0, 3.0, 6.0, -3.0, 0.0],
    ]
    alpha = 0.05
    for d in vectors:
        result = hodges_lehmann_ci_scan(
            d, round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL,
        )
        wp = wilcoxon_pratt(
            d, "two-sided", round_decimals=_ROUND_DECIMALS,
        )
        above_lo = result.ci95_lo < 0.0 or (result.ci95_lo == 0.0 and not result.bound_from_open_interval_lo)
        below_hi = result.ci95_hi > 0.0 or (result.ci95_hi == 0.0 and not result.bound_from_open_interval_hi)
        p_accepts = wp["p_raw"] >= alpha
        assert (above_lo and below_hi) == p_accepts, d


def test_wilcoxon_pratt_greater_is_small_only_for_positive_differences() -> None:
    """The directional test asks whether d is shifted above 0: six positive
    differences give the smallest p, 1/64, and six negative ones give 1."""
    d = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert wilcoxon_pratt(d, "greater", round_decimals=_ROUND_DECIMALS)["p_raw"] == 1 / 64
    assert wilcoxon_pratt([-x for x in d], "greater", round_decimals=_ROUND_DECIMALS)["p_raw"] == 1.0


def test_wilcoxon_pratt_counts_a_floating_point_zero_as_a_zero() -> None:
    """A difference that is 0 in exact arithmetic but computed as about
    1e-17 is a zero, for its sign as for its rank: with five positive
    differences and that zero, the exact two-sided p is 2/32, not 2/64."""
    d = [0.1 + 0.2 - 0.3, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert d[0] != 0.0
    wp = wilcoxon_pratt(d, "two-sided", round_decimals=_ROUND_DECIMALS)
    exact = wilcoxon_pratt([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "two-sided", round_decimals=_ROUND_DECIMALS)
    assert wp["n_nonzero"] == exact["n_nonzero"] == 5
    assert wp["p_raw"] == exact["p_raw"] == 0.0625
    ci = hodges_lehmann_ci_scan(d, round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL)
    exact_ci = hodges_lehmann_ci_scan([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL)
    assert (ci.ci95_lo, ci.ci95_hi) == pytest.approx((exact_ci.ci95_lo, exact_ci.ci95_hi), abs=1e-12)


def test_hodges_lehmann_ci_scan_counterexample_d_1_to_6_finite_not_infinite() -> None:
    """Exact-enumeration counterexample d=[1..6].
    Every Walsh node and every open-interval midpoint from node 1.0 to
    node 6.0 has p >= 0.0625 (hand-computable: m=6 nonzeros, 2^6=64 sign
    patterns, the extreme all-same-sign patterns give the smallest
    two-sided p = 2/64 = 0.03125 at theta values below 1.0 or above 6.0,
    while every theta in [1.0, 6.0] keeps at least one Walsh average on
    each side of theta so no sign pattern is that extreme). Both outer
    unbounded rays are rejected (p=0.03125 < 0.05). A node-only scan
    never tests the outer rays, sees an accepted region
    touching both grid edges, and reports the spuriously infinite
    (-Inf, +Inf) as if the edges were unidentified; the true, tested
    hull is the finite (1.0, 6.0)."""
    d = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    result = hodges_lehmann_ci_scan(
        d, round_decimals=_ROUND_DECIMALS, ci_level=_CI_LEVEL,
    )
    assert result.ci95_lo == pytest.approx(1.0, abs=1e-9)
    assert result.ci95_hi == pytest.approx(6.0, abs=1e-9)
    assert result.bound_from_open_interval_lo is False
    assert result.bound_from_open_interval_hi is False


def test_branching_m_contrast_needs_case_a_or_d_in_all_three_phases() -> None:
    """The branching_m contrast 1/2*(G1+G2) - REST is NA when one phase is
    in case B, C or not estimable, and is kept, not dropped, as an NA row."""
    from cl1.s05_stats import _branching_m_contrast

    cases = {"s1": ("A", "A", "A"), "s2": ("A", "A", "B"), "s3": ("A", "A", "D"), "s4": ("not_estimable", "A", "A")}
    rows = [
        {"folder_utc": f, "phase": phase, "window": "full", "metric": "branching_m",
         "value": {"G1": 0.8, "REST": 0.7, "G2": 0.9}[phase], "case_table1": case}
        for f, triple in cases.items() for phase, case in zip(("G1", "REST", "G2"), triple)
    ]
    contrast = _branching_m_contrast(pd.DataFrame(rows))
    assert list(contrast.index) == ["s1", "s2", "s3", "s4"]
    assert contrast["s1"] == contrast["s3"] == pytest.approx(0.5 * (0.8 + 0.9) - 0.7)
    assert np.isnan(contrast["s2"]) and np.isnan(contrast["s4"])


def test_check_ci_p_invariant_passes_on_consistent_rows() -> None:
    """The common, well-behaved case: p_raw >= alpha with zero inside
    the CI, and p_raw < alpha with zero outside, must not raise."""
    df = pd.DataFrame(
        [
            {"analysis_id": "a", "analysis_set": "primary", "alternative": "two-sided",
             "ci95_lo": -1.0, "ci95_hi": 1.0, "p_raw": 0.5,
             "bound_from_open_interval_lo": False, "bound_from_open_interval_hi": False},
            {"analysis_id": "b", "analysis_set": "primary", "alternative": "two-sided",
             "ci95_lo": 2.0, "ci95_hi": 5.0, "p_raw": 0.01,
             "bound_from_open_interval_lo": False, "bound_from_open_interval_hi": False},
            # A bound at 0 taken from an open interval excludes 0, as p < alpha says.
            {"analysis_id": "e", "analysis_set": "primary", "alternative": "two-sided",
             "ci95_lo": 0.0, "ci95_hi": 5.0, "p_raw": 0.0419921875,
             "bound_from_open_interval_lo": True, "bound_from_open_interval_hi": False},
            # One-sided rows carry a CI too (always two-sided 95%) but
            # must be skipped: the invariant is defined only
            # for two-sided rows.
            {"analysis_id": "c", "analysis_set": "primary", "alternative": "greater",
             "ci95_lo": 3.0, "ci95_hi": 9.0, "p_raw": 0.5},
            # Page rows (no CI at all) must also be skipped, not treated
            # as a violation.
            {"analysis_id": "d", "analysis_set": "primary", "alternative": "greater",
             "ci95_lo": None, "ci95_hi": None, "p_raw": 0.02},
        ]
    )
    check_ci_p_invariant(df, ci_level=0.95)  # must not raise


def test_check_ci_p_invariant_raises_on_inconsistent_row() -> None:
    """If the invariant fails the run stops: the guard fires on a row where
    the CI and p_raw disagree."""
    df = pd.DataFrame(
        [
            {"analysis_id": "neural:branching_m:0.5*(G1+G2)-REST", "analysis_set": "mr_100ms",
             "alternative": "two-sided", "ci95_lo": 0.5, "ci95_hi": 6.5, "p_raw": 0.0546875,
             "bound_from_open_interval_lo": False, "bound_from_open_interval_hi": False},
        ]
    )
    with pytest.raises(CIInvariantError, match="neural:branching_m"):
        check_ci_p_invariant(df, ci_level=0.95)


def test_did_contrast() -> None:
    dG1 = [1.0, 2.0, 3.0]
    dG2 = [3.0, 4.0, 5.0]
    dREST = [0.0, 1.0, 1.0]
    result = did_contrast(dG1, dG2, dREST)
    expected = [0.5 * (1 + 3) - 0, 0.5 * (2 + 4) - 1, 0.5 * (3 + 5) - 1]
    assert np.allclose(result, expected)


# QC resolution: the primary and sensitivity session sets come from a
# dated, versioned file, never from a code fallback that treats every
# session as unflagged.

_FOLDERS = [f"pong_{i:03d}_folder" for i in range(1, 4)]  # 3 synthetic sessions


def _session_qc(folders=_FOLDERS) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "folder_utc": folders,
            "session_order": range(len(folders)),
            "max_same_position_run_session": [2, 2, 2][: len(folders)],
        }
    )


def _manifest(folders=_FOLDERS, measure_ids=("pong_001", "pong_002", "pong_013")) -> pd.DataFrame:
    return pd.DataFrame({"folder_utc": folders, "measure_id": list(measure_ids)})


def test_load_qc_resolution_raises_when_file_missing(tmp_path) -> None:
    """No versioned resolution file -> hard stop, no
    results.csv (MAD = 0 with no resolution means no primary
    results.csv)."""
    with pytest.raises(QCResolutionError):
        load_qc_resolution(tmp_path / "does_not_exist.yaml")


def test_main_stops_before_any_output_when_resolution_missing(tmp_path, monkeypatch) -> None:
    """Integration test: with no qc_resolution.yaml present,
    s05_stats.main() must raise before writing results.csv. main() reads
    the resolution right after design.yaml, before any table."""
    monkeypatch.setattr(s05_stats, "_DEFAULT_QC_RESOLUTION_PATH", tmp_path / "missing_resolution.yaml")
    monkeypatch.setattr(s05_stats, "_DEFAULT_OUTPUT_DIR", tmp_path / "output")
    with pytest.raises(QCResolutionError):
        s05_stats.main()
    assert not (tmp_path / "output" / "results.csv").exists()


def test_session_sets_from_resolution_builds_primary_and_named_sensitivity() -> None:
    resolution = {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": [],
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}},
        "sensitivities": [
            {"name": "sens_excl_pong013", "excluded_measure_ids": ["pong_013"]},
        ],
    }
    session_sets = _session_sets_from_resolution(
        _session_qc(), _manifest(), resolution,
        expected_primary_set="all_26_by_external_resolution",
        expected_sens_sets=["sens_excl_pong013"],
    )
    assert sorted(session_sets["primary"]) == sorted(_FOLDERS)
    assert sorted(session_sets["sens_excl_pong013"]) == sorted(_FOLDERS[:2])


def test_session_sets_from_resolution_raises_on_primary_set_mismatch() -> None:
    resolution = {"primary_set": "sessions_minus_flagged", "excluded_from_primary": [], "sensitivities": []}
    with pytest.raises(QCResolutionError):
        _session_sets_from_resolution(
            _session_qc(), _manifest(), resolution,
            expected_primary_set="all_26_by_external_resolution",
            expected_sens_sets=[],
        )


def test_check_qc_vector_matches_resolution_passes_when_identical() -> None:
    session_qc = _session_qc()  # folder_utc -> max_same_position_run_session == 2 for all
    resolution = {"mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}}}
    _check_qc_vector_matches_resolution(session_qc, resolution)  # must not raise


def test_check_qc_vector_matches_resolution_raises_when_field_missing() -> None:
    """A missing `observed_session_qc` must stop the
    pipeline. It is never read as empty."""
    resolution = {"primary_set": "all_26_by_external_resolution"}
    with pytest.raises(QCResolutionError, match="observed_session_qc"):
        _check_qc_vector_matches_resolution(_session_qc(), resolution)


def test_check_qc_vector_matches_resolution_raises_on_folder_mismatch() -> None:
    """The identity of the sessions must match: a resolution written for
    a different set of sessions is stale."""
    resolution = {
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS[:-1]} | {"some_other_folder": 2}}
    }
    with pytest.raises(QCResolutionError, match="folder set"):
        _check_qc_vector_matches_resolution(_session_qc(), resolution)


def test_check_qc_vector_matches_resolution_raises_on_value_mismatch() -> None:
    """The values must match those of the run: same sessions, different
    observed value, still stale."""
    declared = {f: 2 for f in _FOLDERS}
    declared[_FOLDERS[0]] = 99  # disagrees with the computed vector's 2
    resolution = {"mad_zero_case": {"observed_session_qc": declared}}
    with pytest.raises(QCResolutionError, match="disagree"):
        _check_qc_vector_matches_resolution(_session_qc(), resolution)


def test_missing_declared_sensitivity_stops_the_run() -> None:
    """A sensitivity of design.yaml that qc_resolution.yaml does not declare
    gets no session set, so its rows are missing from results.csv, and the
    analysis-set check stops the run."""
    resolution = {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": [],
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}},
        "sensitivities": [],
    }
    session_sets = _session_sets_from_resolution(
        _session_qc(), _manifest(), resolution,
        expected_primary_set="all_26_by_external_resolution",
        expected_sens_sets=["sens_excl_pong013"],
    )
    assert "sens_excl_pong013" not in session_sets
    with pytest.raises(QCResolutionError, match="analysis_set mismatch"):
        _check_analysis_sets(pd.DataFrame({"analysis_set": list(session_sets)}), ["sens_excl_pong013"])


def test_session_sets_from_resolution_raises_on_unknown_excluded_session() -> None:
    """excluded_from_primary takes session folders: a measure_id there would
    exclude nothing, so the run stops."""
    resolution = {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": ["pong_013"],
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}},
        "sensitivities": [],
    }
    with pytest.raises(QCResolutionError, match="excluded_from_primary"):
        _session_sets_from_resolution(
            _session_qc(), _manifest(), resolution,
            expected_primary_set="all_26_by_external_resolution",
            expected_sens_sets=[],
        )


# Polarity applied once: exercises assemble_results itself (what main()
# calls), not apply_polarity in isolation.

_POL_FOLDERS = ["s1", "s2", "s3"]


def _polarity_pipeline_fixtures():
    """A minimal but complete assemble_results input set: one behavioural
    metric (`ace_ratio`, written raw/unpolarized, as s02 writes
    long.csv) plus trivial, constant data for the four neural metrics
    assemble_results always needs (window=full). This test is about
    ace_ratio's polarity, not neural contrasts, so those are kept
    constant across phases (contrast = 0, no NaNs, nothing to assert on).
    """
    long_rows = []
    ace_t1 = {"s1": 0.2, "s2": 0.3, "s3": 0.1}
    ace_t2 = {"G1": {"s1": 0.5, "s2": 0.6, "s3": 0.4},
              "G2": {"s1": 0.1, "s2": 0.2, "s3": 0.05},
              "REST": {"s1": 0.25, "s2": 0.35, "s3": 0.15}}
    for f in _POL_FOLDERS:
        for phase in ("G1", "REST", "G2"):
            long_rows.append({"folder_utc": f, "phase": phase, "metric": "ace_ratio",
                               "window": "full", "value": 0.3, "case_table1": None, "na_reason": None})
            long_rows.append({"folder_utc": f, "phase": phase, "metric": "ace_ratio",
                               "window": "T1", "value": ace_t1[f], "case_table1": None, "na_reason": None})
            long_rows.append({"folder_utc": f, "phase": phase, "metric": "ace_ratio",
                               "window": "T2", "value": ace_t2[phase][f], "case_table1": None, "na_reason": None})
        for metric in ("burst_rate", "burst_participation", "fano", "branching_m"):
            for phase in ("G1", "REST", "G2"):
                long_rows.append({"folder_utc": f, "phase": phase, "metric": metric,
                                   "window": "full", "value": 1.0, "case_table1": "A", "na_reason": None})
    long_df = pd.DataFrame(long_rows)

    sens_rows = []
    for f in _POL_FOLDERS:
        for phase in ("G1", "REST", "G2"):
            sens_rows.append({
                "folder_utc": f, "phase": phase,
                "fano_250ms": 1.0, "branching_m_100ms": 1.0, "branching_case_100ms": "A",
                "burst_rate_spatial5ch": 1.0, "burst_participation_spatial5ch": 1.0,
                "burst_na_reason_spatial5ch": None,
            })
    neural_sensitivities_df = pd.DataFrame(sens_rows)

    session_qc = pd.DataFrame({"folder_utc": _POL_FOLDERS})
    session_sets = {"primary": list(_POL_FOLDERS)}
    return long_df, session_qc, neural_sensitivities_df, session_sets


def test_assemble_results_applies_ace_ratio_polarity_end_to_end() -> None:
    """The DiD contrast is linear in the T2-T1 deltas, so polarity=-1
    must flip its sign exactly relative to the raw (unpolarized) deltas,
    computed independently here via did_contrast/hodges_lehmann_ci on
    the same raw numbers the long_df fixture encodes, never by calling
    apply_polarity directly. long.csv is raw and nothing downstream
    multiplies by -1, so if assemble_results did not apply the polarity,
    this assertion would fail."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _polarity_pipeline_fixtures()

    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
    )
    results = tables.results
    did_row = results[(results["analysis_set"] == "primary") & (results["family"] == "did") & (results["metric"] == "ace_ratio")]
    assert len(did_row) == 1
    polarized_hl = float(did_row.iloc[0]["estimate_HL"])

    # Independently reconstruct the raw (unpolarized) DiD deltas from the
    # same fixture numbers and compute their HL pseudomedian directly.
    ace_t1 = {"s1": 0.2, "s2": 0.3, "s3": 0.1}
    ace_t2 = {"G1": {"s1": 0.5, "s2": 0.6, "s3": 0.4},
              "G2": {"s1": 0.1, "s2": 0.2, "s3": 0.05},
              "REST": {"s1": 0.25, "s2": 0.35, "s3": 0.15}}
    dG1 = [ace_t2["G1"][f] - ace_t1[f] for f in _POL_FOLDERS]
    dG2 = [ace_t2["G2"][f] - ace_t1[f] for f in _POL_FOLDERS]
    dREST = [ace_t2["REST"][f] - ace_t1[f] for f in _POL_FOLDERS]
    raw_did = did_contrast(dG1, dG2, dREST)
    raw_hl, _, _ = hodges_lehmann_ci(
        raw_did, round_decimals=_ROUND_DECIMALS,
    )

    assert polarized_hl == pytest.approx(-raw_hl)
    assert raw_hl != pytest.approx(0.0)  # otherwise the sign flip would be vacuous


def test_assemble_results_new_sensitivity_set_is_config_only_end_to_end() -> None:
    """A QC exclusion is declarative and needs no new code: adding a session_sets entry
    beyond "primary" makes assemble_results emit a full extra block of
    19-analysis rows for it, the mechanism design.yaml
    stats.sens_sets/qc_resolution.yaml sensitivities already drive for
    sens_excl_pong013 in production. Exercised here with a synthetic
    name and a different excluded session, to show the mechanism is
    generic, not special-cased for that one name."""
    long_df, session_qc, neural_sensitivities_df, _ = _polarity_pipeline_fixtures()
    session_sets = {
        "primary": list(_POL_FOLDERS),
        "sens_synthetic_extra_for_test": [f for f in _POL_FOLDERS if f != "s2"],
    }

    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
    )
    results = tables.results
    # "primary" also seeds the fixed estimator-variant rows
    # (fano_250ms/mr_100ms/spatial_5ch, emitted once regardless of which
    # named session sets exist). The new set must show up alongside
    # them, not replace or suppress them.
    assert "sens_synthetic_extra_for_test" in set(results["analysis_set"])
    assert {"primary", "fano_250ms", "mr_100ms", "spatial_5ch"} <= set(results["analysis_set"])

    primary_rows = results[results["analysis_set"] == "primary"]
    sens_rows = results[results["analysis_set"] == "sens_synthetic_extra_for_test"]
    # A first-class analysis_set block, same shape as "primary": not a
    # stub, and not silently dropped/merged.
    assert len(sens_rows) == len(primary_rows) and len(sens_rows) > 0
    assert set(sens_rows["family"]) == set(primary_rows["family"])
    assert set(sens_rows["metric"]) == set(primary_rows["metric"])


def test_assemble_results_ci_diagnostics_one_row_per_results_row_never_in_results() -> None:
    """diagnostics/ci_diagnostics.csv carries
    exactly one row per results.csv row (same analysis_id/analysis_set
    keys), and none of its columns (achieved_coverage, ci_method, ...)
    ever leak into results.csv itself."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _polarity_pipeline_fixtures()

    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
    )
    assert len(tables.ci_diagnostics) == len(tables.results)
    assert list(tables.ci_diagnostics["analysis_id"]) == list(tables.results["analysis_id"])
    assert "achieved_coverage" not in tables.results.columns
    assert "ci_method" not in tables.results.columns

    # Rows align positionally between the two tables (asserted above), so
    # index the diagnostics table with the results table's own row mask.
    is_page = (tables.results["family"] == "page").to_numpy()
    page_diag = tables.ci_diagnostics[is_page]
    assert (page_diag["ci_method"] == "page_no_ci").all()
    assert page_diag["achieved_coverage"].isna().all()

    is_did = (tables.results["family"] == "did").to_numpy()
    did_diag = tables.ci_diagnostics[is_did]
    assert (did_diag["ci_method"] == "exact").all()
    assert did_diag["achieved_coverage"].notna().all()


def test_assemble_results_masked_rows_only_for_logiei_and_fano_never_mr() -> None:
    """analysis_set=masked rows exist only for burst_rate,
    burst_participation, fano. MR is never masked (a declared limit).
    mask_applied/observable_fraction must reflect the mask, not the
    primary defaults.

    `masked_rows_enabled=True` here, as `main()` sets it:
    observable_fraction and estimator_support are each the
    minimum across the four contributing phases (G1, G2, REST_like_G1,
    REST_like_G2), never the mean, and estimator_support (fano only)
    is a different number from observable_fraction."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _polarity_pipeline_fixtures()
    neural_masked_df = pd.DataFrame({
        "folder_utc": _POL_FOLDERS,
        "burst_rate_masked": [0.1, 0.2, float("nan")],
        "burst_participation_masked": [0.3, 0.4, 0.5],
        "fano_masked": [1.1, 1.2, 1.3],
        "observable_fraction_G1": [0.9, 0.95, 0.92],
        "observable_fraction_G2": [0.88, 0.93, 0.91],
        "observable_fraction_REST_like_G1": [0.80, 0.85, 0.82],  # the real minimum
        "observable_fraction_REST_like_G2": [0.91, 0.94, 0.93],
        "n_fano_bins_excluded_G1": [900, 950, 920], "n_fano_bins_total_G1": [1000, 1000, 1000],
        "n_fano_bins_excluded_G2": [880, 930, 910], "n_fano_bins_total_G2": [1000, 1000, 1000],
        "n_fano_bins_excluded_REST_like_G1": [50, 60, 55], "n_fano_bins_total_REST_like_G1": [1000, 1000, 1000],
        "n_fano_bins_excluded_REST_like_G2": [40, 45, 42], "n_fano_bins_total_REST_like_G2": [1000, 1000, 1000],
    })

    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
        neural_masked_df=neural_masked_df,
        masked_rows_enabled=True,
    )
    masked = tables.results[tables.results["analysis_set"] == "masked"]
    assert sorted(masked["metric"]) == ["burst_participation", "burst_rate", "fano"]
    assert (masked["mask_applied"] == True).all()  # noqa: E712
    assert (masked["observable_fraction"] != 1.0).all()

    fano_row = masked[masked["metric"] == "fano"].iloc[0]
    hl, _, _ = hodges_lehmann_ci(
        [1.1, 1.2, 1.3], round_decimals=_ROUND_DECIMALS,
    )
    assert fano_row["estimate_HL"] == pytest.approx(hl)

    br_row = masked[masked["metric"] == "burst_rate"].iloc[0]
    assert br_row["n_used"] == 2  # the NaN session is dropped, not treated as 0
    assert br_row["n_expected"] == 3
    assert br_row["n_na_reasons"] == "masked_component_na=1"
    assert pd.isna(br_row["estimator_support"])  # event-censoring based, no bins to count

    # The minimum across all four contributing
    # phases, pooled over sessions: the smallest value supplied
    # (REST_like_G1's 0.80), never the mean of all twelve.
    assert fano_row["observable_fraction"] == pytest.approx(0.80)
    # estimator_support (Fano bins used/total) is a different number
    # from observable_fraction. The smallest support
    # here is G1's session s2: (1000-950)/1000 = 0.05.
    assert fano_row["estimator_support"] == pytest.approx(0.05)
    assert fano_row["estimator_support"] != fano_row["observable_fraction"]


def test_assemble_results_masked_minimum_uses_only_contributing_sessions() -> None:
    """observable_fraction and estimator_support of a masked row are minima
    over the sessions that contribute to that row: a session whose masked
    value is NA is left out, and a row with no contributing session is NA."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _polarity_pipeline_fixtures()
    neural_masked_df = pd.DataFrame({
        "folder_utc": _POL_FOLDERS,
        "burst_rate_masked": [0.1, 0.2, float("nan")],
        "burst_participation_masked": [float("nan")] * 3,
        "fano_masked": [1.1, 1.2, 1.3],
        "observable_fraction_G1": [0.9, 0.95, 0.70],  # 0.70: the session with no burst_rate
        "observable_fraction_G2": [0.88, 0.93, 0.91],
        "observable_fraction_REST_like_G1": [0.80, 0.85, 0.82],
        "observable_fraction_REST_like_G2": [0.91, 0.94, 0.93],
        "n_fano_bins_excluded_G1": [900, 950, 920], "n_fano_bins_total_G1": [1000, 1000, 1000],
        "n_fano_bins_excluded_G2": [880, 930, 910], "n_fano_bins_total_G2": [1000, 1000, 1000],
        "n_fano_bins_excluded_REST_like_G1": [50, 60, 55], "n_fano_bins_total_REST_like_G1": [1000, 1000, 1000],
        "n_fano_bins_excluded_REST_like_G2": [40, 45, 42], "n_fano_bins_total_REST_like_G2": [1000, 1000, 1000],
    })
    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
        neural_masked_df=neural_masked_df,
        masked_rows_enabled=True,
    )
    masked = tables.results[tables.results["analysis_set"] == "masked"].set_index("metric")
    assert masked.loc["burst_rate", "observable_fraction"] == pytest.approx(0.80)
    assert masked.loc["fano", "observable_fraction"] == pytest.approx(0.70)
    assert masked.loc["fano", "estimator_support"] == pytest.approx(0.05)
    assert masked.loc["burst_participation", "n_used"] == 0
    assert pd.isna(masked.loc["burst_participation", "observable_fraction"])


# na_reason / n_expected / n_used / sensitivity_vacuous


def _pong013_like_fixtures():
    """4 sessions; s1's REST/T2 is NA with reason "n_rally_0" (mirroring
    the real corpus's one behavioural NA, pong_013/REST/T2). Everything
    else is a well-defined number. `sens_excl_s1` mirrors
    `sens_excl_pong013`: s1 was already absent from the REST/DiD
    contrasts in primary, so excluding it there is vacuous, but it was
    present in the G1/G2 within-phase contrasts, so excluding it there is a
    real removal.
    """
    folders = ["s1", "s2", "s3", "s4"]
    t1 = {"s1": {"G1": 1.0, "REST": 1.0, "G2": 1.0}, "s2": {"G1": 1.0, "REST": 1.0, "G2": 1.0},
          "s3": {"G1": 2.0, "REST": 2.0, "G2": 2.0}, "s4": {"G1": 1.0, "REST": 1.0, "G2": 1.0}}
    t2 = {"s1": {"G1": 2.0, "REST": None, "G2": 2.0}, "s2": {"G1": 3.0, "REST": 2.0, "G2": 3.0},
          "s3": {"G1": 4.0, "REST": 3.0, "G2": 4.0}, "s4": {"G1": 2.0, "REST": 2.0, "G2": 2.0}}

    long_rows = []
    for f in folders:
        for phase in ("G1", "REST", "G2"):
            long_rows.append({"folder_utc": f, "phase": phase, "metric": "hit_miss",
                               "window": "full", "value": 5.0, "case_table1": None, "na_reason": None})
            long_rows.append({"folder_utc": f, "phase": phase, "metric": "hit_miss",
                               "window": "T1", "value": t1[f][phase], "case_table1": None, "na_reason": None})
            t2_value = t2[f][phase]
            long_rows.append({
                "folder_utc": f, "phase": phase, "metric": "hit_miss", "window": "T2",
                "value": t2_value, "case_table1": None,
                "na_reason": "n_rally_0" if t2_value is None else None,
            })
        for metric in ("burst_rate", "burst_participation", "fano", "branching_m"):
            for phase in ("G1", "REST", "G2"):
                long_rows.append({"folder_utc": f, "phase": phase, "metric": metric,
                                   "window": "full", "value": 1.0, "case_table1": "A", "na_reason": None})
    long_df = pd.DataFrame(long_rows)

    sens_rows = []
    for f in folders:
        for phase in ("G1", "REST", "G2"):
            sens_rows.append({
                "folder_utc": f, "phase": phase,
                "fano_250ms": 1.0, "branching_m_100ms": 1.0, "branching_case_100ms": "A",
                "burst_rate_spatial5ch": 1.0, "burst_participation_spatial5ch": 1.0,
                "burst_na_reason_spatial5ch": None,
            })
    neural_sensitivities_df = pd.DataFrame(sens_rows)

    session_qc = pd.DataFrame({"folder_utc": folders})
    session_sets = {"primary": folders, "sens_excl_s1": [f for f in folders if f != "s1"]}
    return long_df, session_qc, neural_sensitivities_df, session_sets


def test_assemble_results_na_reason_and_completeness_fields() -> None:
    """A phase with n_rally = 0 in a window
    produces three NA metrics with a reason, and the results.csv row
    derived from it reports n_expected = 26, n_used = 25 and the count per
    reason (here n_expected=4, n_used=3: same shape, fewer sessions)."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _pong013_like_fixtures()

    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["hit_miss"],
        behaviour_polarity={"hit_miss": 1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
    )
    results = tables.results

    rest_primary = results[
        (results["analysis_set"] == "primary") & (results["analysis_id"] == "intrarun:hit_miss:REST")
    ].iloc[0]
    assert rest_primary["n_expected"] == 4
    assert rest_primary["n_used"] == 3
    assert rest_primary["n_na_reasons"] == "n_rally_0=1"
    assert rest_primary["n_flagged_excluded"] == 0
    assert rest_primary["sensitivity_vacuous"] == False  # noqa: E712 -- primary is never "vacuous"

    did_primary = results[
        (results["analysis_set"] == "primary") & (results["analysis_id"] == "did:hit_miss:0.5*(dG1+dG2)-dREST")
    ].iloc[0]
    assert did_primary["n_used"] == 3
    assert did_primary["n_na_reasons"] == "n_rally_0=1"

    # sens_excl_s1: s1 was already absent from the REST/DiD contrasts in
    # primary (its own NA) -> excluding it there is vacuous.
    rest_sens = results[
        (results["analysis_set"] == "sens_excl_s1") & (results["analysis_id"] == "intrarun:hit_miss:REST")
    ].iloc[0]
    assert rest_sens["n_expected"] == 3
    assert rest_sens["n_used"] == 3
    assert rest_sens["n_flagged_excluded"] == 0
    assert rest_sens["sensitivity_vacuous"] == True  # noqa: E712
    assert pd.isna(rest_sens["n_na_reasons"])  # nothing left to explain

    did_sens = results[
        (results["analysis_set"] == "sens_excl_s1") & (results["analysis_id"] == "did:hit_miss:0.5*(dG1+dG2)-dREST")
    ].iloc[0]
    assert did_sens["sensitivity_vacuous"] == True  # noqa: E712
    assert did_sens["n_flagged_excluded"] == 0

    # s1 was present in the G1 within-phase contrast -> excluding it there is
    # a real removal, never vacuous.
    g1_sens = results[
        (results["analysis_set"] == "sens_excl_s1") & (results["analysis_id"] == "intrarun:hit_miss:G1")
    ].iloc[0]
    assert g1_sens["n_flagged_excluded"] == 1
    assert g1_sens["sensitivity_vacuous"] == False  # noqa: E712


def test_assemble_results_raises_if_na_reason_missing_upstream() -> None:
    """A value that is NA in long.csv with no
    na_reason must stop the pipeline, never emit a silently-unexplained
    NA into results.csv."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _pong013_like_fixtures()
    long_df.loc[
        (long_df["folder_utc"] == "s1") & (long_df["phase"] == "REST") & (long_df["window"] == "T2"),
        "na_reason",
    ] = None  # blank out the reason the fixture had set

    with pytest.raises(ValueError, match="na_reason missing"):
        assemble_results(
            long_df, session_qc, neural_sensitivities_df, session_sets,
            behaviour_metrics=["hit_miss"],
            behaviour_polarity={"hit_miss": 1},
            stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
            force_two_sided=False,
            ci_level=0.95,
            rank_tie_round_decimals=_ROUND_DECIMALS,
            )


def test_assemble_results_no_masked_rows_when_neural_masked_df_absent() -> None:
    long_df, session_qc, neural_sensitivities_df, session_sets = _polarity_pipeline_fixtures()
    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
    )
    assert (tables.results["analysis_set"] == "masked").sum() == 0


def test_assemble_results_masked_rows_withheld_by_default() -> None:
    """Even with a non-empty `neural_masked_df`, masked rows appear only
    when the caller sets `masked_rows_enabled=True` (as `main()` does),
    not only when the table is absent."""
    long_df, session_qc, neural_sensitivities_df, session_sets = _polarity_pipeline_fixtures()
    neural_masked_df = pd.DataFrame({
        "folder_utc": _POL_FOLDERS,
        "burst_rate_masked": [0.1, 0.2, 0.3],
        "burst_participation_masked": [0.3, 0.4, 0.5],
        "fano_masked": [1.1, 1.2, 1.3],
        "observable_fraction_G1": [0.9, 0.95, 0.92],
        "observable_fraction_G2": [0.88, 0.93, 0.91],
    })
    tables = assemble_results(
        long_df, session_qc, neural_sensitivities_df, session_sets,
        behaviour_metrics=["ace_ratio"],
        behaviour_polarity={"ace_ratio": -1},
        stats_alternative_map={"G1": "directional", "G2": "directional", "REST": "two_sided", "neural": "two_sided", "DiD": "two_sided"},
        force_two_sided=False,
        ci_level=0.95,
        rank_tie_round_decimals=_ROUND_DECIMALS,
        neural_masked_df=neural_masked_df,
        # masked_rows_enabled deliberately omitted: must default to False.
    )
    assert (tables.results["analysis_set"] == "masked").sum() == 0


def test_session_sets_from_resolution_raises_on_unknown_measure_id() -> None:
    resolution = {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": [],
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}},
        "sensitivities": [{"name": "sens_excl_pong013", "excluded_measure_ids": ["pong_999"]}],
    }
    with pytest.raises(QCResolutionError, match="not found in manifest"):
        _session_sets_from_resolution(
            _session_qc(), _manifest(), resolution,
            expected_primary_set="all_26_by_external_resolution",
            expected_sens_sets=["sens_excl_pong013"],
        )


@pytest.mark.parametrize("missing", ["excluded_from_primary", "sensitivities"])
def test_session_sets_from_resolution_requires_every_key(missing) -> None:
    """A key missing from qc_resolution.yaml stops s05. It is never read
    as an empty list."""
    resolution = {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": [],
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}},
        "sensitivities": [{"name": "sens_excl_pong013", "excluded_measure_ids": ["pong_013"]}],
    }
    del resolution[missing]
    with pytest.raises(KeyError, match=missing):
        _session_sets_from_resolution(
            _session_qc(), _manifest(), resolution,
            expected_primary_set="all_26_by_external_resolution",
            expected_sens_sets=["sens_excl_pong013"],
        )


def test_session_sets_from_resolution_requires_excluded_measure_ids() -> None:
    resolution = {
        "primary_set": "all_26_by_external_resolution",
        "excluded_from_primary": [],
        "mad_zero_case": {"observed_session_qc": {f: 2 for f in _FOLDERS}},
        "sensitivities": [{"name": "sens_excl_pong013"}],
    }
    with pytest.raises(KeyError, match="excluded_measure_ids"):
        _session_sets_from_resolution(
            _session_qc(), _manifest(), resolution,
            expected_primary_set="all_26_by_external_resolution",
            expected_sens_sets=["sens_excl_pong013"],
        )


def _window_long(folders) -> pd.DataFrame:
    return pd.DataFrame([
        {"folder_utc": f, "phase": p, "metric": "hit_miss", "window": w, "value": 1.0}
        for f in folders for p in ("G1", "REST", "G2") for w in ("T1", "T2")
    ])


def test_behaviour_window_differences_stops_on_a_session_missing_from_the_manifest() -> None:
    """A primary session with no manifest row stops s05: it is never
    written under its folder name."""
    with pytest.raises(KeyError):
        behaviour_window_differences(
            _window_long(_FOLDERS), _manifest(_FOLDERS[:2], measure_ids=("pong_001", "pong_002")),
            _FOLDERS, ["hit_miss"], {"hit_miss": 1.0},
        )


def test_behaviour_window_differences_stops_on_a_missing_long_row() -> None:
    """A session and phase with no T1 row in long.csv stops s05: the cell
    is never read as NaN."""
    long_df = _window_long(_FOLDERS)
    long_df = long_df[~((long_df["folder_utc"] == _FOLDERS[0]) & (long_df["phase"] == "REST") & (long_df["window"] == "T1"))]
    with pytest.raises(ValueError, match="no row for 1 session-phase cell"):
        behaviour_window_differences(long_df, _manifest(), _FOLDERS, ["hit_miss"], {"hit_miss": 1.0})


def test_behaviour_window_differences_shape_and_delta_polarity() -> None:
    """diagnostics/behaviour_window_differences.csv
    must exist with exactly measure_id/phase/metric/T1/T2/delta_raw/
    delta_polarity, one row per primary-session x phase x behavioural
    metric, and delta_polarity = polarity * (T2 - T1) on a resampled
    check."""
    folders = _FOLDERS  # 3 synthetic sessions
    metrics = ["hit_miss", "ace_ratio"]
    polarity = {"hit_miss": 1.0, "ace_ratio": -1.0}
    rng = np.random.default_rng(1234)
    rows = []
    for folder in folders:
        for phase in ("G1", "REST", "G2"):
            for metric in metrics:
                for window in ("T1", "T2"):
                    rows.append({
                        "folder_utc": folder, "phase": phase, "metric": metric,
                        "window": window, "value": float(rng.uniform(0.0, 1.0)),
                    })
    long_df = pd.DataFrame(rows)
    manifest = _manifest(folders, measure_ids=("pong_001", "pong_002", "pong_013"))

    diffs = behaviour_window_differences(long_df, manifest, folders, metrics, polarity)

    assert list(diffs.columns) == ["measure_id", "phase", "metric", "T1", "T2", "delta_raw", "delta_polarity"]
    assert len(diffs) == len(folders) * 3 * len(metrics)
    assert set(diffs["measure_id"]) == {"pong_001", "pong_002", "pong_013"}

    sample = diffs.iloc[5]
    expected_delta_raw = sample["T2"] - sample["T1"]
    expected_delta_polarity = polarity[sample["metric"]] * expected_delta_raw
    assert sample["delta_raw"] == pytest.approx(expected_delta_raw)
    assert sample["delta_polarity"] == pytest.approx(expected_delta_polarity)
    # ace_ratio has polarity -1, so its delta_polarity is the negation of delta_raw.
    ace_row = diffs[diffs["metric"] == "ace_ratio"].iloc[0]
    assert ace_row["delta_polarity"] == pytest.approx(-ace_row["delta_raw"])
