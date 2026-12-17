"""s05_stats - the statistical tests of the 19 prespecified analyses.

Reads manifest.parquet, long.csv, diagnostics/qc_session_note.csv,
diagnostics/neural_sensitivities.csv, diagnostics/neural_masked.csv,
design.yaml and qc_resolution.yaml, and writes results.csv,
diagnostics/ci_diagnostics.csv, diagnostics/event_rate_descriptive.csv and
diagnostics/behaviour_window_differences.csv (columns in CODEBOOK.md). It
does not import `cl`.

It applies the session sets of the QC resolution, once (s02-s04 exclude no
session), and runs the 19 analyses with their declared sensitivities. The
masked rows take the contrasts that s04 censors and writes to
neural_masked.csv. `check_ci_p_invariant` stops the run before results.csv
is written if an interval and its p-value disagree.

event_rate is descriptive, not one of the 19 (design.yaml
`neural.event_rate.role`), so event_rate_descriptive.csv has its median
and IQR per phase and a point estimate of its contrast, with no interval
and no p-value: an interval by test inversion is the outcome of a test.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"
_DEFAULT_QC_RESOLUTION_PATH = Path(__file__).resolve().parent / "qc_resolution.yaml"
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"

_RESULTS_COLUMNS = (
    "analysis_id",
    "analysis_set",
    "family",
    "metric",
    "contrast",
    "window",
    "n_expected",
    "n_used",
    "n_flagged_excluded",
    "n_na_reasons",
    "sensitivity_vacuous",
    "statistic_name",
    "statistic_value",
    "estimate_HL",
    "ci95_lo",
    "ci95_hi",
    "alternative",
    "polarity",
    "mask_applied",
    "observable_fraction",
    "estimator_support",
    "p_raw",
)
"""Column order of results.csv, with `p_raw` last (columns in CODEBOOK.md)."""

_ALTERNATIVE_LABEL = {"directional": "greater", "two_sided": "two-sided"}
"""Maps the labels of design.yaml `stats.alternative` to scipy's, which the
tests below use. Another value raises KeyError."""


# wilcoxon_pratt


def _pratt_signed_ranks(d: np.ndarray, *, round_decimals: int) -> tuple[np.ndarray, np.ndarray]:
    """Pratt's ranks of the nonzero values of `d`, and True where the value
    is positive. |d| is ranked over all n values, zeros included (midranks),
    and the zeros are then left out.

    d is first rounded to `round_decimals` (design.yaml
    `stats.rank_tie_round_decimals`), and ranks, zeros and signs all come
    from the rounded values. So two differences equal in exact arithmetic
    but about 1e-16 apart in floating point share a midrank, and a
    difference that is 0 in exact arithmetic is a zero."""
    rounded = np.round(np.asarray(d, dtype=float), round_decimals)
    nonzero = rounded != 0.0
    ranks = rankdata(np.abs(rounded), method="average")
    return ranks[nonzero], rounded[nonzero] > 0.0


def _signed_rank_pmf(ranks_nz: np.ndarray) -> dict[int, float]:
    """Exact null distribution of 2*T+ under sign flips of `ranks_nz` (Pratt
    midranks, integers or half-integers), as {2*T+: probability}. It is
    built by convolution, as in `page_test`, not by enumerating the 2**m
    sign patterns: each doubled rank `2*r`, an integer, adds an independent
    choice {0: 1/2, 2*r: 1/2}, so every key is an exact integer and the
    result is exact for any m (design.yaml
    `stats.signflip: exact_convolution`). The keys are the reachable values
    of 2*T+ in 0..sum(2*ranks_nz): with no ties and no zeros, the
    m(m+1)/2 + 1 even integers of 0..m(m+1).
    """
    pmf: dict[int, float] = {0: 1.0}
    for r in ranks_nz:
        r2 = int(round(2.0 * float(r)))
        new_pmf: dict[int, float] = defaultdict(float)
        for k, v in pmf.items():
            new_pmf[k] += 0.5 * v
            new_pmf[k + r2] += 0.5 * v
        pmf = dict(new_pmf)
    return pmf


def _signflip_null_p(
    ranks_nz: np.ndarray,
    *,
    Tplus_obs: float,
    alternative: str,
) -> tuple[float, str]:
    """Exact sign-flip p-value of `Tplus_obs`, from the distribution of
    `_signed_rank_pmf`. Extremeness follows design.yaml
    `stats.permutation_extremeness`, on the doubled scale, so that every
    comparison is between exact values: 2*E0 is the sum of the ranks, which
    are integers or half-integers.
    """
    E0_2 = float(ranks_nz.sum())
    Tplus_obs2 = int(round(2.0 * Tplus_obs))
    pmf = _signed_rank_pmf(ranks_nz)
    if alternative == "greater":
        p = sum(prob for t2, prob in pmf.items() if t2 >= Tplus_obs2)
    else:
        p = sum(prob for t2, prob in pmf.items() if abs(t2 - E0_2) >= abs(Tplus_obs2 - E0_2))
    return float(p), "exact"


def _exact_achievable_two_sided_p_values(ranks_nz: np.ndarray) -> np.ndarray:
    """Every two-sided p-value that the exact sign-flip null of these ranks
    can give, sorted: the p of each distinct value of 2*T+ in
    `_signed_rank_pmf`, not only of the observed one. This is the ladder of
    achievable levels, for example 0.0078, 0.0156, 0.0234, 0.0391, 0.0547,
    ... for n = 8 with no ties. The levels are multiples of 1/2**m, but not
    every multiple is reached, with or without ties. With no nonzero rank
    the ladder is [1.0].
    """
    m = len(ranks_nz)
    if m == 0:
        return np.array([1.0])
    E0_2 = float(ranks_nz.sum())
    pmf = _signed_rank_pmf(ranks_nz)
    distinct_T2 = sorted(pmf.keys())
    p_values = np.array(
        [sum(prob for t2, prob in pmf.items() if abs(t2 - E0_2) >= abs(t - E0_2)) for t in distinct_T2]
    )
    return np.unique(p_values)


def ci_coverage_diagnostics(
    d: Sequence[float],
    *,
    round_decimals: int,
    ci_level: float,
) -> dict:
    """How discrete the exact test is on the observed differences, at
    theta = 0, for diagnostics/ci_diagnostics.csv. For n = 8 with no ties a
    test at 5% runs at 3.91%, so `achieved_coverage` is 0.9609. This
    describes the test, not the coverage of the interval, because the zeros
    and ties of d - theta change with theta: [0, 0, 0, 1, 2, 3, 4, 5] gives
    1.0 and the same values plus 10 give 0.96875, for the same interval
    moved by 10.

    `nearest_achievable_alpha` is the largest achievable two-sided p-value
    below `1 - ci_level`, the real size of the test, and `achieved_coverage`
    is 1 minus it. With no achievable p-value below alpha they are 0.0 and
    1.0, and if n itself is that small, for example n = 5, the interval of
    `hodges_lehmann_ci_scan` is (-Inf, +Inf). With no nonzero difference
    `ci_method` is "not_applicable" and both are None.
    """
    arr = np.asarray(d, dtype=float)
    n_used = int(len(arr))
    alpha_target = 1.0 - ci_level
    if n_used == 0:
        return {
            "n_used": 0, "n_nonzero": 0, "ci_method": "not_applicable",
            "nominal_ci_level": ci_level, "nearest_achievable_alpha": None,
            "achieved_coverage": None,
        }
    ranks_nz, _ = _pratt_signed_ranks(arr, round_decimals=round_decimals)
    n_nonzero = len(ranks_nz)
    if n_nonzero == 0:
        return {
            "n_used": n_used, "n_nonzero": 0, "ci_method": "not_applicable",
            "nominal_ci_level": ci_level, "nearest_achievable_alpha": None,
            "achieved_coverage": None,
        }
    achievable_p = _exact_achievable_two_sided_p_values(ranks_nz)
    below = achievable_p[achievable_p < alpha_target]
    nearest_alpha = float(below.max()) if len(below) else 0.0
    return {
        "n_used": n_used, "n_nonzero": n_nonzero, "ci_method": "exact",
        "nominal_ci_level": ci_level, "nearest_achievable_alpha": nearest_alpha,
        "achieved_coverage": 1.0 - nearest_alpha,
    }


def wilcoxon_pratt(
    d: Sequence[float],
    alternative: str,
    *,
    round_decimals: int,
) -> dict:
    """Signed-rank test with Pratt's convention: |d| is ranked over all n
    values (zeros included, midranks) and the zeros are then left out of the
    rank sum T+. p is exact for any n, by sign-flip convolution over the
    nonzero d (design.yaml `stats.signflip: exact_convolution`). scipy's
    `wilcoxon` is not used: it drops the zeros before ranking
    (`test_wilcoxon_pratt_diverges_from_scipy`).

    `alternative` is "greater" (directional, after polarity) or
    "two-sided". When every d is zero, the one sign pattern meets both
    extremeness conditions, so p = 1.0 with no special case.
    """
    arr = np.asarray(d, dtype=float)
    n = len(arr)
    ranks_nz, positive = _pratt_signed_ranks(arr, round_decimals=round_decimals)
    Tplus_obs = float(ranks_nz[positive].sum())

    p, method = _signflip_null_p(
        ranks_nz,
        Tplus_obs=Tplus_obs,
        alternative=alternative,
    )

    return {
        "statistic_name": "pratt_signed_rank_Tplus",
        "statistic_value": Tplus_obs,
        "p_raw": p,
        "n": n,
        "n_nonzero": len(ranks_nz),
        "method": method,
        "alternative": alternative,
    }


# hodges_lehmann_ci_scan


class HLInversionError(ValueError):
    """Raised by `hodges_lehmann_ci_scan` when the test inversion gives no
    single interval: one of the two central Walsh averages is rejected, or
    the accepted cells do not form one contiguous block around them. The run
    stops instead of guessing. The error carries d, the Walsh averages and
    the p of every cell.
    """

    def __init__(self, d: Sequence[float], walsh: np.ndarray, p_grid: np.ndarray, alpha: float) -> None:
        self.d = list(d)
        self.walsh = walsh
        self.p_grid = p_grid
        self.alpha = alpha
        super().__init__(
            "s05_stats.hodges_lehmann_ci_scan: the two-sided test-inversion acceptance "
            f"region is not a single contiguous block at alpha={alpha}, so the "
            "interval is ambiguous. Stopping instead of guessing which region "
            "is 'the' interval."
        )


def _walsh_averages(d: np.ndarray) -> np.ndarray:
    """The n(n + 1)/2 Walsh averages (d_i + d_j)/2 with i <= j, sorted.
    s05, s08 and s09 each have their own copy."""
    n = len(d)
    i, j = np.triu_indices(n)
    return np.sort((d[i] + d[j]) / 2.0)


def _p_at_theta(
    arr: np.ndarray,
    theta: float,
    *,
    round_decimals: int,
) -> float:
    """Two-sided p-value of the Pratt sign-flip test of `arr - theta`
    against 0, the one test used for every cell of the
    `hodges_lehmann_ci_scan` grid."""
    ranks_nz, positive = _pratt_signed_ranks(arr - theta, round_decimals=round_decimals)
    Tplus_obs = float(ranks_nz[positive].sum())
    p, _ = _signflip_null_p(
        ranks_nz,
        Tplus_obs=Tplus_obs,
        alternative="two-sided",
    )
    return p


@dataclass(frozen=True)
class HodgesLehmannCIResult:
    """Result of `hodges_lehmann_ci_scan`: the pseudomedian, its 95% interval
    and the test-inversion diagnostics of `diagnostics/ci_diagnostics.csv`."""

    estimate_HL: float
    ci95_lo: float
    ci95_hi: float
    n_cells_evaluated: int
    n_cells_accepted: int
    bound_from_open_interval_lo: bool
    bound_from_open_interval_hi: bool


def hodges_lehmann_ci_scan(
    d: Sequence[float],
    *,
    round_decimals: int,
    ci_level: float,
) -> HodgesLehmannCIResult:
    """Pseudomedian of the n(n+1)/2 Walsh averages (in general not the
    median of the differences) and its two-sided interval at `ci_level`, by
    inversion of the same Pratt test as `wilcoxon_pratt` (same zeros,
    midranks and null). Raises `HLInversionError` when the inversion gives
    no single interval.

    p(theta) changes only at the Walsh averages (the nodes), so it is
    constant on each open interval between two nodes and on the two outer
    rays. All 2M+1 cells are tested with `_p_at_theta`, since a scan of the
    nodes alone could stop one node short of an edge, or give an infinite
    interval without testing the outer ray. Unlike bisection, the full scan
    assumes no unimodality, so a disconnected acceptance region is detected
    instead of being cut to one side. With n differences there are at most
    n(n+1) + 1 cells, so the scan stays cheap.
    """
    arr = np.asarray(d, dtype=float)
    walsh = _walsh_averages(arr)
    hl = float(np.median(walsh))
    alpha = 1.0 - ci_level
    M = len(walsh)

    eval_kwargs = dict(round_decimals=round_decimals)

    # Cell layout, 2M+1 points in ascending theta order:
    #   index 0        = left outer ray
    #   index 2k+1     (k=0..M-1) = node k, walsh[k]
    #   index 2k       (k=1..M-1) = midpoint between node k-1 and node k
    #   index 2M       = right outer ray
    # A point outside [walsh[0], walsh[-1]] stands for its whole outer ray
    # (p is constant there), so the margin only has to clear the node range.
    margin = max(1.0, walsh[-1] - walsh[0])
    n_cells = 2 * M + 1
    p_full = np.empty(n_cells, dtype=float)
    p_full[0] = _p_at_theta(arr, walsh[0] - margin, **eval_kwargs)
    p_full[-1] = _p_at_theta(arr, walsh[-1] + margin, **eval_kwargs)
    for k in range(M):
        p_full[2 * k + 1] = _p_at_theta(arr, walsh[k], **eval_kwargs)
    for k in range(1, M):
        p_full[2 * k] = _p_at_theta(arr, 0.5 * (walsh[k - 1] + walsh[k]), **eval_kwargs)

    accept = p_full >= alpha

    # The accepted block grows from the two central Walsh nodes (cells
    # 2k+1), which must both accept.
    node_ref = {max(0, M // 2 - 1), min(M - 1, M // 2)}
    ref = {2 * k + 1 for k in node_ref}
    if not all(accept[i] for i in ref):
        raise HLInversionError(d, walsh, p_full, alpha)

    lo, hi = min(ref), max(ref)
    while lo > 0 and accept[lo - 1]:
        lo -= 1
    while hi < n_cells - 1 and accept[hi + 1]:
        hi += 1
    if accept[:lo].any() or accept[hi + 1 :].any():
        raise HLInversionError(d, walsh, p_full, alpha)

    # A bound is infinite when the accepted block reaches an outer ray (cell
    # 0 or n_cells-1), not cut to the range of the nodes: for n = 3 the
    # exact two-sided p is not below 0.25, so every cell accepts and the
    # interval is (-Inf, +Inf). When the edge cell of a finite bound is an
    # open interval, the bound is the node just outside the accepted block
    # and bound_from_open_interval_* is True.
    if lo == 0:
        ci_lo, open_lo = -np.inf, False
    elif lo % 2 == 1:
        ci_lo, open_lo = float(walsh[(lo - 1) // 2]), False
    else:
        ci_lo, open_lo = float(walsh[lo // 2 - 1]), True

    if hi == n_cells - 1:
        ci_hi, open_hi = np.inf, False
    elif hi % 2 == 1:
        ci_hi, open_hi = float(walsh[(hi - 1) // 2]), False
    else:
        ci_hi, open_hi = float(walsh[hi // 2]), True

    return HodgesLehmannCIResult(
        estimate_HL=hl,
        ci95_lo=ci_lo,
        ci95_hi=ci_hi,
        n_cells_evaluated=n_cells,
        n_cells_accepted=int(accept.sum()),
        bound_from_open_interval_lo=open_lo,
        bound_from_open_interval_hi=open_hi,
    )


class CIInvariantError(RuntimeError):
    """Raised when a two-sided results.csv row has 0 in its interval but
    `p_raw < 1 - ci_level`, or the reverse. The interval and the p-value
    come from the same Pratt sign-flip test, so this guard should not fire:
    a violation would mean that they invert different nulls or alpha levels.
    """


def check_ci_p_invariant(results: pd.DataFrame, *, ci_level: float) -> None:
    """Check `0 in interval <=> p_raw >= 1 - ci_level` on every two-sided
    row with an interval and a p-value, and raise `CIInvariantError` if it
    fails. A bound with `bound_from_open_interval_*` True is the node just
    outside the accepted region, so the interval does not contain it.
    One-sided rows (Page and the directional rows) are skipped.
    """
    alpha = 1.0 - ci_level
    bilateral = results[
        (results["alternative"] == "two-sided")
        & results["ci95_lo"].notna()
        & results["ci95_hi"].notna()
        & results["p_raw"].notna()
    ]
    for _, row in bilateral.iterrows():
        lo, hi = float(row["ci95_lo"]), float(row["ci95_hi"])
        above_lo = lo < 0.0 or (lo == 0.0 and not row["bound_from_open_interval_lo"])
        below_hi = hi > 0.0 or (hi == 0.0 and not row["bound_from_open_interval_hi"])
        zero_in_ci = above_lo and below_hi
        p_accepts = float(row["p_raw"]) >= alpha
        if zero_in_ci != p_accepts:
            raise CIInvariantError(
                f"{row['analysis_id']} (analysis_set={row['analysis_set']!r}): "
                f"ci95=[{row['ci95_lo']}, {row['ci95_hi']}] "
                f"{'contains' if zero_in_ci else 'excludes'} zero, but "
                f"p_raw={row['p_raw']} {'>=' if p_accepts else '<'} alpha={alpha} "
                "-- the interval and the p-value disagree."
            )


# page_test


def page_test(values: dict[str, Sequence[float]]) -> dict:
    """Page's L test of the order REST < G1 < G2, one-sided, on values with
    the polarity applied. `values` has the keys "G1", "REST" and "G2", in
    the same session order.

    Per session L_s = 12 + rank_G2 - rank_REST, with midranks, and E0 = 12n
    with or without ties, by the symmetry of the 6 orderings. p is exact:
    under the null the 6 assignments of a session's three values to
    (G1, REST, G2) are equally likely, and the session distributions are
    convolved as {2*L_s: probability}, so that every key is an integer. No
    variance is reported: the closed form Var0 = 2n assumes no ties.
    """
    g1 = np.asarray(values["G1"], dtype=float)
    rest = np.asarray(values["REST"], dtype=float)
    g2 = np.asarray(values["G2"], dtype=float)
    n = len(g1)

    L_obs2 = 0
    null_pmf: dict[int, float] = {0: 1.0}
    for i in range(n):
        triple = (g1[i], rest[i], g2[i])
        r = rankdata(triple, method="average")
        L_obs2 += round(2 * (12 + r[2] - r[1]))

        session_pmf: dict[int, float] = defaultdict(float)
        for perm in permutations(triple):
            rp = rankdata(perm, method="average")
            Ls2 = round(2 * (12 + rp[2] - rp[1]))
            session_pmf[Ls2] += 1.0 / 6.0

        new_pmf: dict[int, float] = defaultdict(float)
        for k1, v1 in null_pmf.items():
            for k2, v2 in session_pmf.items():
                new_pmf[k1 + k2] += v1 * v2
        null_pmf = dict(new_pmf)

    p_raw = sum(prob for total, prob in null_pmf.items() if total >= L_obs2)

    return {
        "statistic_name": "Page_L",
        "statistic_value": L_obs2 / 2.0,
        "p_raw": p_raw,
        "n": n,
        "E0": 12 * n,
        "estimate_HL": None,
        "ci95_lo": None,
        "ci95_hi": None,
        "alternative": "greater",
    }


# did_contrast


def did_contrast(dG1: Any, dG2: Any, dREST: Any) -> np.ndarray:
    """d_i = 0.5*(delta_G1_i + delta_G2_i) - delta_REST_i for each session,
    with delta = T2 - T1 after polarity. The alternative is design.yaml
    `stats.alternative.DiD`.
    """
    return 0.5 * (np.asarray(dG1, dtype=float) + np.asarray(dG2, dtype=float)) - np.asarray(dREST, dtype=float)


# Pivot helpers: pure, no file I/O. long.csv/neural_sensitivities.csv ->
# folder_utc-indexed Series/DataFrames for the assembly functions below.


def _pivot(long_df: pd.DataFrame, metric: str, window: str, value_col: str = "value") -> pd.DataFrame:
    """The folder_utc x phase table of one column of long.csv, for one metric
    and window. A missing phase row of a session raises ValueError, so that
    it is not read as NaN."""
    sub = long_df[(long_df["metric"] == metric) & (long_df["window"] == window)]
    pv = sub.pivot(index="folder_utc", columns="phase", values=value_col)
    if len(sub) != pv.size:
        raise ValueError(
            f"s05_stats: long.csv has no row for {pv.size - len(sub)} session-phase cell(s) of {metric}/{window}."
        )
    return pv


def _full_contrast(long_df: pd.DataFrame, metric: str) -> pd.Series:
    """0.5*(G1+G2)-REST of one metric on the full window. Unlike
    `_branching_m_contrast` it gates nothing: an NA value is already NaN in
    long.csv."""
    pv = _pivot(long_df, metric, "full")
    return 0.5 * (pv["G1"] + pv["G2"]) - pv["REST"]


def _branching_m_contrast(long_df: pd.DataFrame) -> pd.Series:
    """The same contrast for branching_m, NaN unless G1, REST and G2 are all
    in case A or D (design.yaml `neural.branching.contrast_policy`)."""
    pv = _pivot(long_df, "branching_m", "full")
    case = _pivot(long_df, "branching_m", "full", value_col="case_table1")
    valid = case.isin(["A", "D"]).all(axis=1)
    contrast = 0.5 * (pv["G1"] + pv["G2"]) - pv["REST"]
    return contrast.where(valid)


def _sens_contrast(sens_df: pd.DataFrame, value_col: str) -> pd.Series:
    pv = sens_df.pivot(index="folder_utc", columns="phase", values=value_col)
    return 0.5 * (pv["G1"] + pv["G2"]) - pv["REST"]


def _sens_branching_m_contrast(sens_df: pd.DataFrame) -> pd.Series:
    pv = sens_df.pivot(index="folder_utc", columns="phase", values="branching_m_100ms")
    case = sens_df.pivot(index="folder_utc", columns="phase", values="branching_case_100ms")
    valid = case.isin(["A", "D"]).all(axis=1)
    contrast = 0.5 * (pv["G1"] + pv["G2"]) - pv["REST"]
    return contrast.where(valid)


def _combine_reasons(*reason_series: pd.Series) -> pd.Series:
    """The first non-null reason, in argument order, across folder_utc-indexed
    Series aligned on the index. When a value is NA for more than one reason
    the first one is kept."""
    # The inputs can share a name (two "G1" columns of two pivots), so they
    # are renamed to their positions: with duplicate labels combined[col]
    # would not be a Series.
    combined = pd.concat([s.rename(i) for i, s in enumerate(reason_series)], axis=1)
    result = pd.Series(None, index=combined.index, dtype=object)
    for col in combined.columns:
        result = result.where(result.notna(), combined[col])
    return result


def _format_reason_counts(reasons: pd.Series) -> str | None:
    """`n_na_reasons` of a row: "reason=count" pairs sorted by reason and
    joined by semicolons, or None when there is no NA cell."""
    if len(reasons) == 0:
        return None
    counts = reasons.value_counts()
    return ";".join(f"{reason}={int(count)}" for reason, count in counts.sort_index().items())


def _completeness_fields(
    present_full: pd.Series,
    reason_full: pd.Series,
    *,
    idx: pd.Index,
    primary_sessions: Sequence[str],
    analysis_set: str,
) -> dict:
    """`n_expected`, `n_used`, `n_flagged_excluded`, `n_na_reasons` and
    `sensitivity_vacuous` of one results.csv row.

    `present_full` is True, by folder_utc, where the session's value enters
    the statistic, and `reason_full` gives the na_reason where it does not.
    Both cover all sessions, not only `idx`, so that the sessions a set
    removes can be looked up. A session of `idx` with no value and no reason
    raises ValueError. For a set other than "primary", `n_flagged_excluded`
    counts the sessions of `primary_sessions` it removes that had a value,
    and `sensitivity_vacuous` is True when it removes sessions but none of
    them had a value.
    """
    present_idx = present_full.reindex(idx).fillna(False).astype(bool)
    n_expected = len(idx)
    n_used = int(present_idx.sum())

    na_folders = present_idx.index[~present_idx]
    reasons = reason_full.reindex(na_folders)
    missing = reasons[reasons.isna()].index.tolist()
    if missing:
        raise ValueError(
            f"na_reason missing for NA cell(s) {missing}: every NA value must "
            "carry a non-empty na_reason."
        )
    n_na_reasons = _format_reason_counts(reasons)

    if analysis_set == "primary":
        n_flagged_excluded = 0
        sensitivity_vacuous = False
    else:
        excluded = [f for f in primary_sessions if f not in set(idx)]
        still_present = [f for f in excluded if bool(present_full[f])]
        n_flagged_excluded = len(still_present)
        sensitivity_vacuous = bool(excluded) and not still_present

    return {
        "n_expected": n_expected,
        "n_used": n_used,
        "n_flagged_excluded": n_flagged_excluded,
        "n_na_reasons": n_na_reasons,
        "sensitivity_vacuous": sensitivity_vacuous,
    }


def _reason_from_na(pivot_df: pd.DataFrame, reason: str) -> pd.DataFrame:
    """`reason` wherever `pivot_df` is NaN and None elsewhere, for a metric
    whose NA has one cause and no na_reason upstream, such as fano
    (design.yaml `neural.fano.zero_mean`)."""
    return pivot_df.isna().map(lambda is_na: reason if is_na else None)


def _branching_case_reason(case_df: pd.DataFrame) -> pd.DataFrame:
    """The reason, by phase, why the branching_m contrast is NA
    (`_branching_m_contrast`): "case_not_estimable" or "case_not_a_or_d",
    and None in case A or D. s04 writes a case for every phase, so
    `case_table1` is not NaN."""

    def _reason(case: Any) -> str | None:
        if case == "not_estimable":
            return "case_not_estimable"
        if case not in ("A", "D"):
            return "case_not_a_or_d"
        return None

    return case_df.map(_reason)


def apply_polarity(x, *, polarity: float):
    """`x * polarity`, with the polarity of design.yaml `behaviour.polarity`
    (ace_ratio -1, since a lower ace ratio is the better outcome). NaN stays
    NaN. long.csv stays raw because other stages read it too, so s05 applies
    the polarity before testing: to the full-window values of the Page test
    and, through `_t2_minus_t1`, to T1 and T2. `behaviour_window_differences`
    computes `polarity * delta_raw` itself.
    """
    return x * polarity


def behaviour_window_differences(
    long_df: pd.DataFrame,
    manifest: pd.DataFrame,
    primary_folders: Sequence[str],
    behaviour_metrics: Sequence[str],
    behaviour_polarity: dict[str, float],
) -> pd.DataFrame:
    """The rows of diagnostics/behaviour_window_differences.csv, one per
    primary session, phase and behavioural metric (columns in CODEBOOK.md).
    Fig. 3 reads this file instead of recomputing the window values, since
    figures derive no number. A session missing from the manifest raises
    KeyError, and a missing long.csv row raises ValueError (`_pivot`)."""
    manifest_measure_id = manifest.drop_duplicates("folder_utc").set_index("folder_utc")["measure_id"]
    rows: list[dict[str, Any]] = []
    for metric in behaviour_metrics:
        polarity = behaviour_polarity[metric]
        t1 = _pivot(long_df, metric, "T1")
        t2 = _pivot(long_df, metric, "T2")
        for folder in primary_folders:
            measure_id = manifest_measure_id[folder]
            for phase in ("G1", "REST", "G2"):
                t1v = float(t1.loc[folder, phase])
                t2v = float(t2.loc[folder, phase])
                delta_raw = t2v - t1v
                rows.append({
                    "measure_id": measure_id, "phase": phase, "metric": metric,
                    "T1": t1v, "T2": t2v, "delta_raw": delta_raw, "delta_polarity": polarity * delta_raw,
                })
    return pd.DataFrame(rows, columns=["measure_id", "phase", "metric", "T1", "T2", "delta_raw", "delta_polarity"])


def _t2_minus_t1(long_df: pd.DataFrame, metric: str, *, polarity: float) -> pd.DataFrame:
    """T2 - T1 of a behavioural metric by folder_utc and phase, after
    `apply_polarity`. The polarity is a sign (±1), so applying it to T1 and
    T2 before the difference equals applying it to the difference."""
    t1 = apply_polarity(_pivot(long_df, metric, "T1"), polarity=polarity)
    t2 = apply_polarity(_pivot(long_df, metric, "T2"), polarity=polarity)
    return t2 - t1


# QC resolution. MAD is 0 on the campaign, which leaves qc_session_note
# undefined, so the primary and sensitivity session sets are a dated
# decision read from a versioned file, not a fallback in the code
# (design.yaml `qc.ball_qc.mad_zero_resolution`).


class QCResolutionError(RuntimeError):
    """Raised when qc_resolution.yaml is missing or does not fit design.yaml
    or this run (`_session_sets_from_resolution`,
    `_check_qc_vector_matches_resolution`), and when the analysis sets of
    results.csv differ from those of design.yaml (`_check_analysis_sets`).
    The run stops before results.csv is written.
    """


def load_qc_resolution(path: Path = _DEFAULT_QC_RESOLUTION_PATH) -> dict:
    """Read qc_resolution.yaml. Raises `QCResolutionError` if the file does
    not exist, so that no results.csv is written."""
    if not path.exists():
        raise QCResolutionError(
            f"s05_stats: no QC resolution file at {path} (design.yaml "
            "qc.ball_qc.mad_zero_resolution: external_file_required). "
            "The primary and sensitivity session sets are a dated, versioned "
            "decision, not a code convention -- stopping here "
            "instead of assuming every session is unflagged. No "
            "results.csv is written."
        )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _check_qc_vector_matches_resolution(session_qc: pd.DataFrame, resolution: dict) -> None:
    """Check that the resolution was written for this run's QC vector:
    `mad_zero_case.observed_session_qc` of qc_resolution.yaml (folder_utc ->
    `max_same_position_run_session`) must have the same sessions and values
    as `session_qc`. A missing or empty field, a missing or extra session or
    a different value raises `QCResolutionError`, since the resolution is
    then stale.
    """
    declared = resolution.get("mad_zero_case", {}).get("observed_session_qc")
    if not declared:
        raise QCResolutionError(
            "s05_stats: qc_resolution.yaml has no mad_zero_case."
            "observed_session_qc -- the resolution must be "
            "bound to this run's own session QC vector by identity and "
            "value, not just by a human-readable summary string. Stopping "
            "instead of treating a missing field as an empty, always-"
            "matching one."
        )
    computed = dict(zip(session_qc["folder_utc"], session_qc["max_same_position_run_session"]))
    declared_folders, computed_folders = set(declared), set(computed)
    if declared_folders != computed_folders:
        raise QCResolutionError(
            "s05_stats: qc_resolution.yaml's observed_session_qc folder set "
            f"does not match this run's QC vector -- missing "
            f"{sorted(computed_folders - declared_folders)}, unexpected "
            f"{sorted(declared_folders - computed_folders)}. A resolution "
            "written for different data stops the run; it is never reused."
        )
    mismatched = {f: (declared[f], computed[f]) for f in computed if declared[f] != computed[f]}
    if mismatched:
        raise QCResolutionError(
            "s05_stats: qc_resolution.yaml's observed_session_qc values "
            f"disagree with this run's freshly computed QC vector for "
            f"{sorted(mismatched)}: {mismatched} (declared, computed). The "
            "resolution file is out of date; stopping rather than "
            "reinterpreting it."
        )


def _session_sets_from_resolution(
    session_qc: pd.DataFrame,
    manifest: pd.DataFrame,
    resolution: dict,
    *,
    expected_primary_set: str,
    expected_sens_sets: Sequence[str],
) -> dict[str, list[str]]:
    """The session lists (`analysis_set` -> `[folder_utc, ...]`) of the QC
    resolution. Its `primary_set` must equal design.yaml `stats.primary_set`,
    each sensitivity name must be in `stats.sens_sets` and its QC vector
    must match (`_check_qc_vector_matches_resolution`), or the run stops.
    `excluded_from_primary` names folder_utc values, while a sensitivity
    names the sessions it excludes by `measure_id`, mapped to folder_utc
    through manifest.parquet. An unknown folder or measure_id raises
    `QCResolutionError`.
    """
    if resolution.get("primary_set") != expected_primary_set:
        raise QCResolutionError(
            f"s05_stats: qc_resolution.yaml declares primary_set="
            f"{resolution.get('primary_set')!r}, but design.yaml "
            f"stats.primary_set={expected_primary_set!r} -- stale or "
            "mismatched resolution file, stopping instead of guessing "
            "which one is authoritative."
        )

    _check_qc_vector_matches_resolution(session_qc, resolution)

    all_folders = session_qc["folder_utc"].tolist()
    excluded_primary = set(resolution["excluded_from_primary"])
    unknown_primary = sorted(excluded_primary - set(all_folders))
    if unknown_primary:
        raise QCResolutionError(
            f"s05_stats: qc_resolution.yaml excluded_from_primary names {unknown_primary!r}, "
            "which are not session folders (folder_utc) of this run -- stopping "
            "instead of silently excluding nothing."
        )
    session_sets = {"primary": [f for f in all_folders if f not in excluded_primary]}

    measure_to_folder = dict(zip(manifest["measure_id"], manifest["folder_utc"]))
    declared = {s["name"]: s for s in resolution["sensitivities"]}
    # The sensitivities that exclude sessions are a decision, declared in
    # qc_resolution.yaml and resolved here through the manifest. The others
    # of design.yaml `stats.sens_sets` change the test or the estimator and
    # are built in `assemble_results`. A name unknown to design.yaml means a
    # stale resolution, and the run stops.
    unknown_names = [name for name in declared if name not in expected_sens_sets]
    if unknown_names:
        raise QCResolutionError(
            f"s05_stats: qc_resolution.yaml declares sensitivity set(s) "
            f"{unknown_names!r} that design.yaml stats.sens_sets does not know -- "
            "stale or mismatched resolution file, stopping."
        )
    for name in declared:
        excluded_ids = declared[name]["excluded_measure_ids"]
        unknown = [mid for mid in excluded_ids if mid not in measure_to_folder]
        if unknown:
            raise QCResolutionError(
                f"s05_stats: qc_resolution.yaml sensitivity {name!r} names "
                f"measure_id(s) {unknown!r} not found in manifest.parquet -- "
                "stopping instead of silently excluding nothing."
            )
        excluded_folders = {measure_to_folder[mid] for mid in excluded_ids}
        session_sets[name] = [f for f in all_folders if f not in excluded_folders]

    return session_sets


def _check_analysis_sets(results: pd.DataFrame, sens_sets: Sequence[str]) -> None:
    """Raise `QCResolutionError` unless the analysis sets of results.csv are
    "primary" and the entries of design.yaml `stats.sens_sets`. A
    sensitivity that excludes sessions but is not declared in
    qc_resolution.yaml has no rows, so it stops the run here, as does a set
    that design.yaml does not declare."""
    emitted = set(results["analysis_set"].unique())
    expected_sets = {"primary"} | set(sens_sets)
    if emitted != expected_sets:
        raise QCResolutionError(
            "s05_stats: results.csv analysis_set mismatch: emitted "
            f"{sorted(emitted)!r} vs design.yaml {{'primary'}} + stats.sens_sets = "
            f"{sorted(expected_sets)!r} -- a sensitivity is hardcoded, missing, "
            "or misnamed; stopping instead of shipping an undeclared set."
        )


# assemble_results


_CI_DIAGNOSTICS_COLUMNS = (
    "analysis_id",
    "analysis_set",
    "family",
    "metric",
    "contrast",
    "window",
    "n_used",
    "n_nonzero",
    "ci_method",
    "nominal_ci_level",
    "nearest_achievable_alpha",
    "achieved_coverage",
    "n_cells_evaluated",
    "n_cells_accepted",
    "bound_from_open_interval_lo",
    "bound_from_open_interval_hi",
)
"""Columns of diagnostics/ci_diagnostics.csv, one row per results.csv row
(columns in CODEBOOK.md). `achieved_coverage` describes how discrete the
test is (`ci_coverage_diagnostics`), not the coverage of the interval. The
columns of the test-inversion grid of `hodges_lehmann_ci_scan` are empty
on a Page row and on a row with no value. A row whose differences are all
zero has `ci_method` "not_applicable" but an interval and its grid."""


@dataclass(frozen=True)
class ResultsTables:
    """The tables returned by `assemble_results`."""

    results: pd.DataFrame
    ci_diagnostics: pd.DataFrame


def _wp_row(
    *,
    analysis_id: str,
    analysis_set: str,
    family: str,
    metric: str,
    contrast: str,
    window: str,
    d_series: pd.Series,
    alternative: str,
    polarity: float | None,
    round_decimals: int,
    ci_level: float,
    completeness: dict,
    mask_applied: bool = False,
    observable_fraction: float = 1.0,
    estimator_support: float | None = 1.0,
) -> dict:
    d = d_series.dropna().to_numpy(dtype=float)
    n = len(d)
    base = {
        "analysis_id": analysis_id, "analysis_set": analysis_set, "family": family,
        "metric": metric, "contrast": contrast, "window": window,
        **completeness,
        "alternative": alternative, "polarity": polarity,
        "mask_applied": mask_applied, "observable_fraction": observable_fraction,
        "estimator_support": estimator_support,
    }
    no_ci_diag = {
        "n_used": n, "n_nonzero": 0, "ci_method": "not_applicable",
        "nominal_ci_level": ci_level, "nearest_achievable_alpha": None, "achieved_coverage": None,
        "n_cells_evaluated": None, "n_cells_accepted": None,
        "bound_from_open_interval_lo": None, "bound_from_open_interval_hi": None,
    }
    if n == 0:
        return {
            **base,
            "statistic_name": "pratt_signed_rank_Tplus", "statistic_value": None,
            "estimate_HL": None, "ci95_lo": None, "ci95_hi": None, "p_raw": None,
            **no_ci_diag,
        }
    wp = wilcoxon_pratt(d, alternative, round_decimals=round_decimals)
    scan = hodges_lehmann_ci_scan(d, round_decimals=round_decimals, ci_level=ci_level)
    # The interval diagnostics go to diagnostics/ci_diagnostics.csv:
    # assemble_results takes only _RESULTS_COLUMNS from this dict for
    # results.csv.
    ci_diag = ci_coverage_diagnostics(d, round_decimals=round_decimals, ci_level=ci_level)
    return {
        **base,
        "statistic_name": wp["statistic_name"], "statistic_value": wp["statistic_value"],
        "estimate_HL": scan.estimate_HL, "ci95_lo": scan.ci95_lo, "ci95_hi": scan.ci95_hi, "p_raw": wp["p_raw"],
        **ci_diag,
        "n_cells_evaluated": scan.n_cells_evaluated,
        "n_cells_accepted": scan.n_cells_accepted,
        "bound_from_open_interval_lo": scan.bound_from_open_interval_lo,
        "bound_from_open_interval_hi": scan.bound_from_open_interval_hi,
    }


def _page_row(
    *,
    analysis_id: str,
    analysis_set: str,
    metric: str,
    values: dict[str, pd.Series],
    polarity: float | None,
    completeness: dict,
) -> dict:
    aligned = pd.concat({k: v for k, v in values.items()}, axis=1).dropna()
    n = len(aligned)
    if n == 0:
        pt = {"statistic_value": None, "p_raw": None}
    else:
        pt = page_test({k: aligned[k].to_numpy(dtype=float) for k in ("G1", "REST", "G2")})
    return {
        "analysis_id": analysis_id, "analysis_set": analysis_set, "family": "page",
        "metric": metric, "contrast": "REST<G1<G2", "window": "full",
        **completeness,
        "statistic_name": "Page_L", "statistic_value": pt["statistic_value"],
        "estimate_HL": None, "ci95_lo": None, "ci95_hi": None,
        "alternative": "greater", "polarity": polarity,
        "mask_applied": False, "observable_fraction": 1.0, "estimator_support": 1.0, "p_raw": pt["p_raw"],
        # Page tests an order, not a location, so it has no pseudomedian
        # and no interval. Its ci_diagnostics.csv row says so in
        # `ci_method`.
        "n_used": n, "n_nonzero": None, "ci_method": "page_no_ci",
        "nominal_ci_level": None, "nearest_achievable_alpha": None, "achieved_coverage": None,
        "n_cells_evaluated": None, "n_cells_accepted": None,
        "bound_from_open_interval_lo": None, "bound_from_open_interval_hi": None,
    }


def assemble_results(
    long_df: pd.DataFrame,
    session_qc: pd.DataFrame,
    neural_sensitivities_df: pd.DataFrame,
    session_sets: dict[str, list[str]],
    *,
    behaviour_metrics: Sequence[str],
    behaviour_polarity: dict[str, float],
    stats_alternative_map: dict[str, str],
    force_two_sided: bool,
    ci_level: float,
    rank_tie_round_decimals: int,
    neural_masked_df: pd.DataFrame | None = None,
    masked_rows_enabled: bool = False,
) -> ResultsTables:
    """The results.csv and ci_diagnostics.csv tables: the 19 primary rows
    and the sensitivity rows, each labelled by `analysis_set` (columns in
    CODEBOOK.md). Raises `CIInvariantError` if `check_ci_p_invariant` fails.

    `session_sets` holds the primary set and the sensitivities that exclude
    sessions (`_session_sets_from_resolution`), so this function takes no QC
    decision. The other sensitivities of design.yaml `stats.sens_sets` are
    built on the primary set. The masked rows come from `neural_masked_df`
    (s04's diagnostics/neural_masked.csv) when `masked_rows_enabled` is
    True, as `main()` sets it, and cover burst_rate, burst_participation and
    fano, not the branching ratio, a stated limitation.
    """
    neural_metrics = ("burst_rate", "burst_participation", "fano", "branching_m")
    # From design.yaml `stats.alternative`: the within-phase rows take the
    # alternative of their phase (base_alt below), and the
    # difference-in-differences rows and the neural rows one each. With
    # `force_two_sided`, each directional primary within-phase or
    # difference-in-differences row also gets a two-sided replicate in the
    # `two_sided` set.
    did_alt = _ALTERNATIVE_LABEL[stats_alternative_map["DiD"]]
    neural_alt = _ALTERNATIVE_LABEL[stats_alternative_map["neural"]]

    session_sets = dict(session_sets)

    primary_sessions = session_sets["primary"]

    common = dict(
        round_decimals=rank_tie_round_decimals,
        ci_level=ci_level,
    )

    rows: list[dict] = []

    for analysis_set, sessions in session_sets.items():
        idx = pd.Index(sessions, name="folder_utc")

        def _completeness(present_full: pd.Series, reason_full: pd.Series) -> dict:
            return _completeness_fields(
                present_full, reason_full, idx=idx, primary_sessions=primary_sessions, analysis_set=analysis_set
            )

        for metric in behaviour_metrics:
            polarity = behaviour_polarity[metric]

            pv_full = apply_polarity(_pivot(long_df, metric, "full"), polarity=polarity)
            reason_full_window = _pivot(long_df, metric, "full", value_col="na_reason")
            page_present_full = pv_full[["G1", "REST", "G2"]].notna().all(axis=1)
            page_reason_full = _combine_reasons(
                reason_full_window["G1"], reason_full_window["REST"], reason_full_window["G2"]
            )
            rows.append(_page_row(
                analysis_id=f"page:{metric}:REST<G1<G2",
                analysis_set=analysis_set,
                metric=metric,
                values={
                    "G1": pv_full["G1"].reindex(idx), "REST": pv_full["REST"].reindex(idx),
                    "G2": pv_full["G2"].reindex(idx),
                },
                polarity=polarity,
                completeness=_completeness(page_present_full, page_reason_full),
            ))

            delta_full = _t2_minus_t1(long_df, metric, polarity=polarity)
            reason_t1 = _pivot(long_df, metric, "T1", value_col="na_reason")
            reason_t2 = _pivot(long_df, metric, "T2", value_col="na_reason")
            delta = delta_full.reindex(idx)
            for phase in ("G1", "G2", "REST"):
                base_alt = _ALTERNATIVE_LABEL[stats_alternative_map[phase]]
                phase_completeness = _completeness(
                    delta_full[phase].notna(), _combine_reasons(reason_t1[phase], reason_t2[phase])
                )
                rows.append(_wp_row(
                    analysis_id=f"intrarun:{metric}:{phase}",
                    analysis_set=analysis_set, family="intrarun", metric=metric,
                    contrast=phase, window="T2-T1", d_series=delta[phase],
                    alternative=base_alt, polarity=polarity,
                    completeness=phase_completeness, **common,
                ))
                if force_two_sided and analysis_set == "primary" and base_alt == "greater":
                    rows.append(_wp_row(
                        analysis_id=f"intrarun:{metric}:{phase}",
                        analysis_set="two_sided", family="intrarun", metric=metric,
                        contrast=phase, window="T2-T1", d_series=delta[phase],
                        alternative="two-sided", polarity=polarity,
                        completeness=phase_completeness, **common,
                    ))

            d_did_full = pd.Series(
                did_contrast(delta_full["G1"], delta_full["G2"], delta_full["REST"]), index=delta_full.index
            )
            did_present_full = delta_full[["G1", "G2", "REST"]].notna().all(axis=1)
            did_reason_full = _combine_reasons(
                reason_t1["G1"], reason_t2["G1"], reason_t1["G2"], reason_t2["G2"],
                reason_t1["REST"], reason_t2["REST"],
            )
            rows.append(_wp_row(
                analysis_id=f"did:{metric}:0.5*(dG1+dG2)-dREST",
                analysis_set=analysis_set, family="did", metric=metric,
                contrast="0.5*(dG1+dG2)-dREST", window="T2-T1",
                d_series=d_did_full.reindex(idx),
                alternative=did_alt, polarity=polarity,
                completeness=_completeness(did_present_full, did_reason_full), **common,
            ))
            if force_two_sided and analysis_set == "primary" and did_alt == "greater":
                rows.append(_wp_row(
                    analysis_id=f"did:{metric}:0.5*(dG1+dG2)-dREST",
                    analysis_set="two_sided", family="did", metric=metric,
                    contrast="0.5*(dG1+dG2)-dREST", window="T2-T1",
                    d_series=d_did_full.reindex(idx),
                    alternative="two-sided", polarity=polarity,
                    completeness=_completeness(did_present_full, did_reason_full), **common,
                ))

        for metric in neural_metrics:
            if metric == "branching_m":
                contrast_full = _branching_m_contrast(long_df)
                case_full = _pivot(long_df, "branching_m", "full", value_col="case_table1")
                case_reason = _branching_case_reason(case_full)
                reason_full = _combine_reasons(case_reason["G1"], case_reason["REST"], case_reason["G2"])
            else:
                contrast_full = _full_contrast(long_df, metric)
                if metric == "fano":
                    reason_pv = _reason_from_na(_pivot(long_df, "fano", "full"), "fano_c_bar_zero")
                else:  # burst_rate, burst_participation: real na_reason column (s04)
                    reason_pv = _pivot(long_df, metric, "full", value_col="na_reason")
                reason_full = _combine_reasons(reason_pv["G1"], reason_pv["REST"], reason_pv["G2"])
            rows.append(_wp_row(
                analysis_id=f"neural:{metric}:0.5*(G1+G2)-REST",
                analysis_set=analysis_set, family="neural", metric=metric,
                contrast="0.5*(G1+G2)-REST", window="full",
                d_series=contrast_full.reindex(idx),
                alternative=neural_alt, polarity=None,
                completeness=_completeness(contrast_full.notna(), reason_full), **common,
            ))

        if analysis_set == "primary":
            fano_sens_full = _sens_contrast(neural_sensitivities_df, "fano_250ms")
            fano_sens_reason_pv = _reason_from_na(
                neural_sensitivities_df.pivot(index="folder_utc", columns="phase", values="fano_250ms"),
                "fano_c_bar_zero",
            )
            rows.append(_wp_row(
                analysis_id="neural:fano:0.5*(G1+G2)-REST",
                analysis_set="fano_250ms", family="neural", metric="fano",
                contrast="0.5*(G1+G2)-REST", window="full", d_series=fano_sens_full.reindex(idx),
                alternative=neural_alt, polarity=None,
                completeness=_completeness(
                    fano_sens_full.notna(),
                    _combine_reasons(fano_sens_reason_pv["G1"], fano_sens_reason_pv["REST"], fano_sens_reason_pv["G2"]),
                ),
                **common,
            ))
            mr_sens_full = _sens_branching_m_contrast(neural_sensitivities_df)
            case_100_full = neural_sensitivities_df.pivot(index="folder_utc", columns="phase", values="branching_case_100ms")
            case_100_reason = _branching_case_reason(case_100_full)
            rows.append(_wp_row(
                analysis_id="neural:branching_m:0.5*(G1+G2)-REST",
                analysis_set="mr_100ms", family="neural", metric="branching_m",
                contrast="0.5*(G1+G2)-REST", window="full", d_series=mr_sens_full.reindex(idx),
                alternative=neural_alt, polarity=None,
                completeness=_completeness(
                    mr_sens_full.notna(),
                    _combine_reasons(case_100_reason["G1"], case_100_reason["REST"], case_100_reason["G2"]),
                ),
                **common,
            ))
            for metric in ("burst_rate", "burst_participation"):
                sp_sens_full = _sens_contrast(neural_sensitivities_df, f"{metric}_spatial5ch")
                sp_reason_pv = neural_sensitivities_df.pivot(
                    index="folder_utc", columns="phase", values="burst_na_reason_spatial5ch"
                )
                rows.append(_wp_row(
                    analysis_id=f"neural:{metric}:0.5*(G1+G2)-REST",
                    analysis_set="spatial_5ch", family="neural", metric=metric,
                    contrast="0.5*(G1+G2)-REST", window="full", d_series=sp_sens_full.reindex(idx),
                    alternative=neural_alt, polarity=None,
                    completeness=_completeness(
                        sp_sens_full.notna(),
                        _combine_reasons(sp_reason_pv["G1"], sp_reason_pv["REST"], sp_reason_pv["G2"]),
                    ),
                    **common,
                ))

            if masked_rows_enabled and neural_masked_df is not None and not neural_masked_df.empty:
                masked_by_folder = neural_masked_df.set_index("folder_utc")
                obs_frac_cols = [
                    "observable_fraction_G1", "observable_fraction_G2",
                    "observable_fraction_REST_like_G1", "observable_fraction_REST_like_G2",
                ]
                # estimator_support (bins used over total) exists for fano
                # only, since the burst metrics are censored by IEI, not by
                # bin.
                fano_excluded_cols = [f"n_fano_bins_excluded_{p}" for p in ("G1", "G2", "REST_like_G1", "REST_like_G2")]
                fano_total_cols = [f"n_fano_bins_total_{p}" for p in ("G1", "G2", "REST_like_G1", "REST_like_G2")]

                for metric in ("burst_rate", "burst_participation", "fano"):
                    masked_series_full = masked_by_folder[f"{metric}_masked"]
                    masked_reason_full = _reason_from_na(masked_series_full.to_frame("v"), "masked_component_na")["v"]
                    # observable_fraction and estimator_support are the
                    # minimum over the four phases that enter
                    # `0.5*[(G1-R_mG1)+(G2-R_mG2)]` and over the sessions
                    # that contribute to this row, never the mean. NA when
                    # no session contributes.
                    contributing = masked_by_folder.loc[masked_series_full.reindex(idx).dropna().index]
                    obs_frac = contributing[obs_frac_cols].to_numpy(dtype=float)
                    min_obs_frac = float(obs_frac.min()) if obs_frac.size else None
                    total = contributing[fano_total_cols].to_numpy(dtype=float)
                    support = (total - contributing[fano_excluded_cols].to_numpy(dtype=float)) / total
                    min_fano_support = float(support.min()) if support.size else None
                    rows.append(_wp_row(
                        analysis_id=f"neural:{metric}:0.5*(G1+G2)-REST",
                        analysis_set="masked", family="neural", metric=metric,
                        contrast="0.5*[(G1-R_mG1)+(G2-R_mG2)]", window="full",
                        d_series=masked_series_full.reindex(idx),
                        alternative=neural_alt, polarity=None,
                        completeness=_completeness(masked_series_full.notna(), masked_reason_full),
                        mask_applied=True, observable_fraction=min_obs_frac,
                        estimator_support=min_fano_support if metric == "fano" else None,
                        **common,
                    ))

    results = pd.DataFrame(rows)[list(_RESULTS_COLUMNS)]
    ci_diagnostics = pd.DataFrame(rows)[list(_CI_DIAGNOSTICS_COLUMNS)]

    # Checked before returning, not after writing: a violated invariant
    # stops the run instead of leaving a contradictory row on disk.
    check_ci_p_invariant(pd.DataFrame(rows), ci_level=ci_level)

    return ResultsTables(results=results, ci_diagnostics=ci_diagnostics)


# main() takes no command-line arguments: the stages pass data to each
# other only through the files on disk.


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
    """Run as `python cl1/s05_stats.py`, with no arguments, after s01-s04
    have written manifest.parquet, long.csv, diagnostics/qc_session_note.csv,
    diagnostics/neural_sensitivities.csv and diagnostics/neural_masked.csv
    to `_DEFAULT_OUTPUT_DIR`.
    """
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    behaviour = design["behaviour"]
    stats_cfg = design["stats"]

    # Read right after design.yaml, before any output of s01-s04, so that an
    # unresolved QC state stops the run before results.csv is attempted.
    print(f"Loading QC resolution from {_DEFAULT_QC_RESOLUTION_PATH} ...", flush=True)
    resolution = load_qc_resolution(_DEFAULT_QC_RESOLUTION_PATH)

    if stats_cfg["signflip"] != "exact_convolution":
        raise ValueError(
            f"design.yaml stats.signflip={stats_cfg['signflip']!r} is not a "
            "recognised policy -- only 'exact_convolution' is implemented."
        )

    long_df = pd.read_csv(_DEFAULT_OUTPUT_DIR / "long.csv", float_precision="round_trip")
    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)
    diagnostics_dir = _DEFAULT_OUTPUT_DIR / "diagnostics"
    session_qc = pd.read_csv(diagnostics_dir / "qc_session_note.csv", float_precision="round_trip")
    neural_sensitivities_df = pd.read_csv(diagnostics_dir / "neural_sensitivities.csv", float_precision="round_trip")
    neural_masked_df = pd.read_csv(diagnostics_dir / "neural_masked.csv", float_precision="round_trip")

    session_sets = _session_sets_from_resolution(
        session_qc,
        manifest,
        resolution,
        expected_primary_set=stats_cfg["primary_set"],
        expected_sens_sets=stats_cfg["sens_sets"],
    )

    print("Assembling results.csv (19 primary analyses + sensitivities) ...", flush=True)
    # masked is one of design.yaml `stats.sens_sets`, and
    # `_check_analysis_sets` stops the run if its rows are missing.
    tables = assemble_results(
        long_df,
        session_qc,
        neural_sensitivities_df,
        session_sets,
        behaviour_metrics=behaviour["metrics"],
        behaviour_polarity=behaviour["polarity"],
        stats_alternative_map=stats_cfg["alternative"],
        force_two_sided=stats_cfg["force_two_sided"],
        ci_level=stats_cfg["ci_level"],
        rank_tie_round_decimals=stats_cfg["rank_tie_round_decimals"],
        neural_masked_df=neural_masked_df,
        masked_rows_enabled=True,
    )
    _check_analysis_sets(tables.results, stats_cfg["sens_sets"])
    tables.results.to_csv(_DEFAULT_OUTPUT_DIR / "results.csv", index=False, lineterminator="\n")
    ci_diagnostics_path = _DEFAULT_OUTPUT_DIR / stats_cfg["ci_coverage_reported_in"]
    ci_diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    tables.ci_diagnostics.to_csv(ci_diagnostics_path, index=False, lineterminator="\n")

    print("Computing event_rate_descriptive diagnostics ...", flush=True)
    primary_idx = pd.Index(session_sets["primary"], name="folder_utc")
    er_pivot = _pivot(long_df, "event_rate", "full").loc[primary_idx]
    er_contrast = _full_contrast(long_df, "event_rate").loc[primary_idx]
    rows: list[dict[str, Any]] = []
    for phase in ("G1", "REST", "G2"):
        vals = er_pivot[phase].dropna().to_numpy(dtype=float)
        q1, q3 = np.percentile(vals, [25, 75])
        rows.append(
            {"phase": phase, "n": len(vals), "median": float(np.median(vals)), "iqr": float(q3 - q1), "point_estimate": None}
        )
    d = er_contrast.dropna().to_numpy(dtype=float)
    # Hodges-Lehmann point estimate only, with no interval: event_rate is
    # descriptive (design.yaml `neural.event_rate.role`).
    point_estimate = float(np.median(_walsh_averages(d)))
    rows.append({"phase": "contrast", "n": len(d), "median": None, "iqr": None, "point_estimate": point_estimate})
    pd.DataFrame(rows).to_csv(diagnostics_dir / "event_rate_descriptive.csv", index=False, lineterminator="\n")

    print("Computing behaviour_window_differences diagnostics ...", flush=True)
    window_diffs = behaviour_window_differences(
        long_df, manifest, session_sets["primary"], behaviour["metrics"], behaviour["polarity"],
    )
    window_diffs.to_csv(diagnostics_dir / "behaviour_window_differences.csv", index=False, lineterminator="\n")

    n_primary = int((tables.results["analysis_set"] == "primary").sum())
    print(
        f"s05_stats: wrote results.csv ({len(tables.results)} row(s), {n_primary} primary) "
        f"and 3 diagnostics file(s) to {diagnostics_dir}."
    )


if __name__ == "__main__":
    main()
