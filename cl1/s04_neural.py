"""s04_neural - channel and network bursts, Fano factor, branching ratio and
event rate of the recorded activity.

An event is a spike detected by the CL1 on one electrode, with no spike
sorting (CODEBOOK.md). Reads manifest.parquet, events.parquet,
stims.parquet, ticks.parquet, session_meta.json, long.csv and design.yaml,
appends the neural rows to long.csv and writes nine tables to diagnostics/
(columns in CODEBOOK.md). It tests no contrast: s05 does. It imports
neither `cl` nor another stage.

Every phase is cut to [t0, t0 + T_valid) before any computation, with t0
its first gamestate tick and T_valid design.yaml
`windows.analysis_window_s`. Every phase of manifest.parquet gets its rows,
NA where a value cannot be computed.

The burst thresholds come from REST and are applied unchanged to the three
phases: the logIEI threshold of each electrode (`logiei_thresholds`) and
the network-burst threshold of the session, from the intervals between
consecutive channel-burst onsets (IBeI) of REST.

The branching ratio is the multistep regression estimate of Wilting &
Priesemann 2018 (doi:10.1038/s41467-018-04725-4), through mrestimator, with
the validity tests of their Supplementary Note 5 and the cases of their
Supplementary Table 1 (design.yaml `neural.branching`). Two of the tests
identify Poisson-compatible count statistics, case D (`branching_ratio`).
The epochs of a phase give a diagnostic only
(`branching_epoch_diagnostics`).

The stimulation mask (design.yaml `mask`) is a sensitivity analysis of
burst_rate, burst_participation and fano, which s05 turns into the masked
rows of results.csv. REST has no stimulus of its own, so it is masked once
with the blind windows of G1 and once with those of G2, each moved onto the
time base of REST. The branching ratio is not masked.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import mrestimator as mre
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.optimize import OptimizeWarning

# mrestimator logs, rather than raises, when it reshapes a 1D activity array
# into one trial, which is expected for the CL1's continuous recordings.
logging.getLogger("mrestimator").setLevel(logging.ERROR)

_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# LOWESS (MATLAB smooth(y, span, 'lowess') documented algorithm)


def _lowess_wls(x: np.ndarray, y: np.ndarray, *, span: int) -> np.ndarray:
    """LOWESS as MATLAB documents `smooth(y, span, 'lowess')`: a degree-1
    fit with tricube weights over a window of `span` points, with no
    robustness iterations. The window is shifted, not shrunk, at the edges,
    and holds all the points when there are fewer than `span`. `main()`
    checks that design.yaml `neural.burst_logIEI.smoothing` asks for this.

    `x` must be evenly spaced, as in the log-histograms it smooths. The
    golden-fixture test in tests/test_s04_neural.py checks it against an
    independent implementation.
    """
    n = len(x)
    span = min(span, n)
    half = span // 2
    smoothed = np.empty(n, dtype=float)
    for i in range(n):
        lo = i - half
        hi = lo + span
        if lo < 0:
            lo, hi = 0, span
        if hi > n:
            hi, lo = n, n - span
        xi = x[lo:hi]
        yi = y[lo:hi]
        d = np.abs(xi - x[i])
        dmax = d.max()
        w = np.ones_like(d) if dmax == 0 else (1.0 - np.clip(d / dmax, 0.0, 1.0) ** 3) ** 3
        X = np.vstack([np.ones_like(xi), xi]).T
        sqrt_w = np.sqrt(w)
        # lstsq rather than the normal equations, so that a rank-deficient
        # window (too few distinct x values in a sparse histogram) gives a
        # minimum-norm fit instead of raising.
        beta, *_ = np.linalg.lstsq(sqrt_w[:, None] * X, sqrt_w * yi, rcond=None)
        smoothed[i] = beta[0] + beta[1] * x[i]
    return smoothed


# Log-histogram, peaks and void, shared by logIEI and logIBeI


def _log_histogram(values_ms: np.ndarray, *, bin_width_log10: float) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of log10(values_ms) with bins of `bin_width_log10`. Returns
    (bin_centers, counts)."""
    log_v = np.log10(np.asarray(values_ms, dtype=float))
    lo = math.floor(log_v.min() / bin_width_log10) * bin_width_log10
    hi = math.ceil(log_v.max() / bin_width_log10) * bin_width_log10
    n_bins = max(1, round((hi - lo) / bin_width_log10))
    edges = lo + np.arange(n_bins + 1) * bin_width_log10
    counts, _ = np.histogram(log_v, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return centers, counts.astype(float)


def _find_peaks(g: np.ndarray, *, min_distance: int) -> list[int]:
    """Indices of the local maxima of `g`, the bins at least as high as
    their neighbours and higher than one of them, kept tallest first
    (leftmost first among equal heights) when at least `min_distance` bins
    from every peak already kept."""
    n = len(g)
    candidates = [
        i
        for i in range(n)
        if (i == 0 or g[i] >= g[i - 1])
        and (i == n - 1 or g[i] >= g[i + 1])
        and ((i > 0 and g[i] > g[i - 1]) or (i < n - 1 and g[i] > g[i + 1]))
    ]
    chosen: list[int] = []
    for i in sorted(candidates, key=lambda idx: -g[idx]):
        if all(abs(i - c) >= min_distance for c in chosen):
            chosen.append(i)
    return sorted(chosen)


def _void_between(g: np.ndarray, i_peak1: int, i_peak2: int) -> tuple[float, int]:
    """void = 1 - g(min)/sqrt(g(p1)*g(p2)) at the minimum between two peaks.
    Returns (void, index_of_min)."""
    lo, hi = min(i_peak1, i_peak2), max(i_peak1, i_peak2)
    window = g[lo : hi + 1]
    i_min_rel = int(np.argmin(window))
    i_min = lo + i_min_rel
    denom = math.sqrt(g[i_peak1] * g[i_peak2])
    if denom <= 0:
        return -math.inf, i_min
    return 1.0 - g[i_min] / denom, i_min


def _adaptive_log_threshold(
    intervals_ms: Sequence[float],
    *,
    bin_width_log10: float,
    span_bins: int,
    peak_min_distance_bins: int,
    void_min: float,
    round_decimals: int,
    peak1_max_ms: float | None = None,
) -> tuple[float | None, float | None]:
    """Threshold search shared by logIEI and the network-burst logIBeIH:
    histogram of log10 intervals, LOWESS, peaks, then a walk from a first
    (intra-burst) peak to the first later peak whose void reaches
    `void_min`. The threshold is the centre of the bin at the minimum
    between the two. With `peak1_max_ms` (logIEI) the first peak is the
    tallest with its centre at or below it, and without it (logIBeIH) the
    tallest of all.

    Peaks and void are found on the LOWESS curve rounded to `round_decimals`
    (design.yaml `neural.burst_logIEI.smoothing.round_decimals`). The curve
    has plateaus whose values are equal in exact arithmetic but differ by
    about 1e-16 between libraries and platforms, so rounding makes the
    choice reproducible. `_lowess_wls` returns the raw curve, which its
    golden-fixture test checks.

    Returns (threshold_ms, void), or (None, None) with fewer than two
    positive intervals, no first peak or no later peak whose void reaches
    `void_min`. The caller then excludes or reports NA, with no default.
    """
    values = np.asarray(intervals_ms, dtype=float)
    values = values[values > 0]
    if len(values) < 2:
        return None, None
    centers, counts = _log_histogram(values, bin_width_log10=bin_width_log10)
    smoothed = np.round(_lowess_wls(centers, counts, span=span_bins), round_decimals)
    peaks = _find_peaks(smoothed, min_distance=peak_min_distance_bins)
    if not peaks:
        return None, None

    if peak1_max_ms is not None:
        log_cap = math.log10(peak1_max_ms)
        eligible_p1 = [p for p in peaks if centers[p] <= log_cap]
        if not eligible_p1:
            return None, None
        i_peak1 = max(eligible_p1, key=lambda p: smoothed[p])
    else:
        i_peak1 = max(peaks, key=lambda p: smoothed[p])

    later_peaks = sorted(p for p in peaks if p > i_peak1)
    for i_peak2 in later_peaks:
        void, i_min = _void_between(smoothed, i_peak1, i_peak2)
        if void >= void_min:
            return float(10 ** centers[i_min]), float(void)
    return None, None


def _ibeith_calibration_diagnosis(
    ibei_ms: Sequence[float],
    *,
    bin_width_log10: float,
    span_bins: int,
    peak_min_distance_bins: int,
    void_min: float,
    round_decimals: int,
) -> tuple[str, float | None]:
    """Why the network-burst threshold of a session is not estimable, and
    the best void reached when a later peak exists: the `na_reason` and
    `void` columns of `diagnostics/neural_network_burst_calibration.csv`.
    `ibei_ms` holds the intervals between consecutive channel-burst onsets
    of REST (IBeI), the input of `_adaptive_log_threshold` in `main`.

    It repeats the steps of `_adaptive_log_threshold` (same histogram, same
    rounded LOWESS curve, tallest first peak) to tell apart fewer than two
    positive intervals, no peak, no peak after the tallest one (which is
    then at the longest intervals) and a best void below `void_min`. It
    computes no threshold of its own.
    """
    values = np.asarray(ibei_ms, dtype=float)
    values = values[values > 0]
    if len(values) < 2:
        return "too_few_channel_burst_onsets_in_rest", None
    centers, counts = _log_histogram(values, bin_width_log10=bin_width_log10)
    smoothed = np.round(_lowess_wls(centers, counts, span=span_bins), round_decimals)
    peaks = _find_peaks(smoothed, min_distance=peak_min_distance_bins)
    if not peaks:
        return "no_peaks_in_onset_histogram", None
    i_peak1 = max(peaks, key=lambda p: smoothed[p])
    later_peaks = sorted(p for p in peaks if p > i_peak1)
    if not later_peaks:
        return "tallest_peak_is_last_no_later_peak", None
    best_void = max(_void_between(smoothed, i_peak1, p)[0] for p in later_peaks)
    return "void_below_threshold", float(best_void)


# logIEI thresholds (per channel, REST-calibrated)


def logiei_thresholds(
    rest: dict[int, Sequence[float]],
    *,
    bin_width_log10: float,
    span_bins: int,
    peak_min_distance_bins: int,
    intra_burst_peak_max_ms: float,
    void_min: float,
    ieith_exclusion_ms: float,
    round_decimals: int,
) -> tuple[dict[int, float], dict[int, float], set[int]]:
    """Per-electrode logIEI thresholds (Pasquale et al. 2010), from REST
    only. `main` applies them unchanged to G1, REST and G2.

    `rest` maps an electrode to its REST event times (s). Returns
    (IEIth_c, void_c, eligible_set), with IEIth_c in ms. An electrode is
    excluded, with no fallback threshold, when it has no threshold (too few
    events, no first peak at or below `intra_burst_peak_max_ms` or no later
    peak whose void reaches `void_min`, see `_adaptive_log_threshold`), or
    when its threshold exceeds `ieith_exclusion_ms` (design.yaml
    `neural.burst_logIEI.exclusion_triggers`). It stays in `IEIth_c` and
    `void_c`, as `inf` and `nan` when it has no threshold, so that the
    reason can be reported, and is left out of `eligible_set`.
    """
    ieith_c: dict[int, float] = {}
    void_c: dict[int, float] = {}
    eligible: set[int] = set()

    for channel, timestamps in rest.items():
        ts = np.sort(np.asarray(timestamps, dtype=float))
        if len(ts) < 2:
            ieith_c[channel] = math.inf
            void_c[channel] = math.nan
            continue
        iei_ms = np.diff(ts) * 1000.0
        threshold_ms, void = _adaptive_log_threshold(
            iei_ms,
            bin_width_log10=bin_width_log10,
            span_bins=span_bins,
            peak_min_distance_bins=peak_min_distance_bins,
            void_min=void_min,
            round_decimals=round_decimals,
            peak1_max_ms=intra_burst_peak_max_ms,
        )
        if threshold_ms is None:
            ieith_c[channel] = math.inf
            void_c[channel] = math.nan
            continue
        ieith_c[channel] = threshold_ms
        void_c[channel] = void
        # _adaptive_log_threshold returns a threshold only when its void
        # reaches void_min, so the void needs no second check here.
        if threshold_ms <= ieith_exclusion_ms:
            eligible.add(channel)

    return ieith_c, void_c, eligible


# Channel bursts (two-threshold rule + merge)


@dataclass(frozen=True)
class ChannelBurst:
    channel: int
    t_start: float
    t_end: float
    n_events: int


def _core_runs(
    iei_ms: np.ndarray, threshold_ms: float, *, censored: np.ndarray | None = None
) -> list[tuple[int, int]]:
    """Maximal runs of consecutive events, as inclusive index pairs, whose
    gaps are all < `threshold_ms`. A censored gap (`censored[i]` True)
    joins no run, whatever its length."""
    runs: list[tuple[int, int]] = []
    n_iei = len(iei_ms)

    def _joins(i: int) -> bool:
        return iei_ms[i] < threshold_ms and not (censored is not None and censored[i])

    i = 0
    while i < n_iei:
        if _joins(i):
            i0 = i
            while i < n_iei and _joins(i):
                i += 1
            runs.append((i0, i))
        else:
            i += 1
    return runs


def _extend_run(
    i0: int, i1: int, iei_ms: np.ndarray, threshold_ms: float, *, censored: np.ndarray | None = None
) -> tuple[int, int]:
    n_iei = len(iei_ms)

    def _joins(i: int) -> bool:
        return iei_ms[i] < threshold_ms and not (censored is not None and censored[i])

    while i0 > 0 and _joins(i0 - 1):
        i0 -= 1
    while i1 < n_iei and _joins(i1):
        i1 += 1
    return i0, i1


def channel_bursts(
    events: Sequence[float],
    IEIth: float,
    *,
    channel: int = -1,
    min_events_burst: int,
    core_iei_ms: float,
    blind: Sequence[tuple[float, float]] | None = None,
) -> list[ChannelBurst]:
    """Bursts of one electrode under the two-threshold rule (design.yaml
    `neural.burst_logIEI`). If IEIth <= `core_iei_ms`, a burst is a run of
    IEIs < IEIth. Otherwise cores of IEIs < `core_iei_ms` are extended on
    both sides while IEI < IEIth, and cores joined by gaps < IEIth extend to
    the same run, which is kept once. A burst has at least
    `min_events_burst` events.

    `blind`, for the stimulation mask, holds the blind windows of the phase
    (`blind_windows`). A gap that overlaps one of them joins no run, so the
    masked detection does not rely on a gap the detector may not have seen.
    The caller passes the unmasked REST threshold as `IEIth`.
    """
    ts = np.sort(np.asarray(events, dtype=float))
    n = len(ts)
    if n < min_events_burst:
        return []
    iei_ms = np.diff(ts) * 1000.0
    censored = _iei_censored_mask(ts, blind=blind) if blind is not None else None

    if IEIth <= core_iei_ms:
        runs = _core_runs(iei_ms, IEIth, censored=censored)
    else:
        cores = _core_runs(iei_ms, core_iei_ms, censored=censored)
        extended = [_extend_run(i0, i1, iei_ms, IEIth, censored=censored) for (i0, i1) in cores]
        runs = sorted(set(extended))

    bursts = []
    for i0, i1 in runs:
        n_events = i1 - i0 + 1
        if n_events >= min_events_burst:
            bursts.append(
                ChannelBurst(channel=channel, t_start=float(ts[i0]), t_end=float(ts[i1]), n_events=n_events)
            )
    return bursts


# Network bursts (REST-frozen logIBeIH + spatial threshold)


@dataclass(frozen=True)
class NetworkBurst:
    t_start: float
    t_end: float
    channels: frozenset[int]


class NetworkBurstOverlapError(RuntimeError):
    """Raised by `network_bursts` when a network burst starts before the
    previous one ends: grouping onsets by gaps below IBeIth can leave a long
    channel burst running past the first onset of the next group. The
    bursts are not merged or reordered.
    """

    def __init__(self, *, index: int, prev: "NetworkBurst", cur: "NetworkBurst") -> None:
        self.index = index
        self.prev = prev
        self.cur = cur
        super().__init__(
            f"s04_neural.network_bursts: network burst #{index} "
            f"[{cur.t_start}, {cur.t_end}) overlaps the previous burst "
            f"[{prev.t_start}, {prev.t_end}): overlapping network bursts are "
            "reported, never merged or reordered."
        )


def network_bursts(
    bursts: dict[int, Sequence[ChannelBurst]],
    *,
    IBeIth_ms: float | None,
    spatial_min_channels: int,
) -> list[NetworkBurst] | None:
    """Network bursts of one phase. The channel-burst onsets of all the
    electrodes of `bursts`, in time order, are grouped while consecutive
    onsets are less than `IBeIth_ms` apart. A group with at least
    `spatial_min_channels` electrodes is a network burst, from its first
    onset to the latest end of its channel bursts. Two overlapping network
    bursts raise `NetworkBurstOverlapError`.

    `IBeIth_ms` is the threshold of the session, set once on REST by
    `_adaptive_log_threshold`. None means that REST gave no threshold: the
    function then returns None, not `[]`, so that the caller reports NA with
    its reason instead of a zero.
    """
    if IBeIth_ms is None:
        return None

    onsets: list[tuple[float, ChannelBurst]] = []
    for channel, channel_bursts_ in bursts.items():
        for cb in channel_bursts_:
            onsets.append((cb.t_start, cb))
    onsets.sort(key=lambda pair: pair[0])
    if not onsets:
        return []

    groups: list[list[ChannelBurst]] = [[onsets[0][1]]]
    for (t_prev, _), (t_cur, cb) in zip(onsets, onsets[1:]):
        gap_ms = (t_cur - t_prev) * 1000.0
        if gap_ms < IBeIth_ms:
            groups[-1].append(cb)
        else:
            groups.append([cb])

    network: list[NetworkBurst] = []
    for group in groups:
        channels = frozenset(cb.channel for cb in group)
        if len(channels) >= spatial_min_channels:
            network.append(
                NetworkBurst(
                    t_start=min(cb.t_start for cb in group),
                    t_end=max(cb.t_end for cb in group),
                    channels=channels,
                )
            )

    # The network bursts are sorted by `t_start`, so an overlap, if any,
    # shows between two consecutive ones.
    for i in range(1, len(network)):
        prev, cur = network[i - 1], network[i]
        if cur.t_start < prev.t_end:
            raise NetworkBurstOverlapError(index=i, prev=prev, cur=cur)

    return network


def burst_rate(bursts: list[NetworkBurst] | None, T_valid: float, *, n_eligible: int, spatial_min: int) -> float | None:
    """B / T_valid. NA, never 0, when n_eligible is below the spatial
    threshold in use (design.yaml `neural.burst_logIEI.na_rule`), and when
    `bursts is None` (REST logIBeIH not estimable, `na_rule_IBeIth`). B == 0
    with n_eligible at or above the threshold gives burst_rate = 0.
    """
    if n_eligible < spatial_min:
        return None
    if bursts is None:
        return None
    return len(bursts) / T_valid


def burst_participation(bursts: list[NetworkBurst] | None, *, n_eligible: int, spatial_min: int) -> float | None:
    """(1/B) * sum_b k_b / n_eligible, with k_b the number of electrodes in
    burst b. NA in the cases of `burst_rate`, and also when B == 0, since a
    mean over zero bursts is undefined.
    """
    if n_eligible < spatial_min:
        return None
    if bursts is None:
        return None
    if len(bursts) == 0:
        return None
    return sum(len(b.channels) / n_eligible for b in bursts) / len(bursts)


def network_burst_na_reason(
    bursts: list[NetworkBurst] | None, *, n_eligible: int, spatial_min: int
) -> str | None:
    """Why `burst_rate` or `burst_participation` is NA, for the three NA
    rules of design.yaml (`na_rule_IBeIth` requires a reason, not only an
    NA). Returns None when neither is NA.
    """
    if n_eligible < spatial_min:
        return "n_eligible_lt_spatial_min"
    if bursts is None:
        return "IBeIth_not_estimable"
    if len(bursts) == 0:
        return "B_eq_0"  # burst_rate is 0 here, not NA; only burst_participation is NA
    return None


# Fano factor


def fano(counts: Sequence[float], *, ddof: int) -> tuple[float | None, float, int, float | None]:
    """F = Var(C) / C_bar, with C_t the event count pooled over the
    measuring electrodes in bin t and `ddof` from design.yaml
    `neural.fano.ddof`. Returns (F, C_bar, n_bin, zero_bin_fraction), which
    are reported together (design.yaml `neural.fano.report_per_scale`). F is
    None with no bin or C_bar == 0, and NaN with too few bins for `ddof`.

    F = 1 means a variance equal to the mean at that bin width, and F > 1
    overdispersion.
    """
    arr = np.asarray(counts, dtype=float)
    n_bin = len(arr)
    if n_bin == 0:
        return None, 0.0, 0, None
    zero_bin_fraction = float((arr == 0.0).mean())
    c_bar = float(arr.mean())
    if c_bar == 0.0:
        return None, c_bar, n_bin, zero_bin_fraction
    variance = float(arr.var(ddof=ddof)) if n_bin > ddof else float("nan")
    return variance / c_bar, c_bar, n_bin, zero_bin_fraction


# Stimulation-blanking mask (design.yaml `mask`), a sensitivity analysis of
# burst_rate, burst_participation and fano. It is a lower bound on the
# censoring: recovery or train effects beyond the blind window are not
# modelled.


def blind_windows(stim_timestamps: Sequence[float], *, b_det_ms: float) -> list[tuple[float, float]]:
    """The union of `[t, t + b_det_ms/1000)` over the stimulus times of a
    phase, one window per pulse (design.yaml `mask.retrigger_per_pulse`), as
    sorted disjoint intervals in s. It applies to every electrode
    (design.yaml `mask.scope`), not only the stimulated ones.
    """
    b_det_s = b_det_ms / 1000.0
    raw = sorted((float(t), float(t) + b_det_s) for t in stim_timestamps)
    if not raw:
        return []
    merged = [raw[0]]
    for start, end in raw[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _translate_blind_windows(
    windows: Sequence[tuple[float, float]], *, from_t0: float, to_t0: float
) -> list[tuple[float, float]]:
    """Move the blind windows of one phase onto the time base of another
    (design.yaml `mask.rest_window_realignment`), keeping their time from
    the phase start. In their own absolute time, for example G1's windows
    on REST, they would fall outside that phase and leave it uncensored.
    """
    shift = to_t0 - from_t0
    return [(s + shift, e + shift) for s, e in windows]


def observable_fraction(windows: Sequence[tuple[float, float]], *, t0: float, t1: float) -> float:
    """`1 - union(blind_windows)/T_valid` (design.yaml
    `mask.observable_fraction_def`), one value per phase. `windows` is
    clipped to `[t0, t1]`: a window across a phase boundary counts only for
    its part inside.
    """
    T_valid = t1 - t0
    covered = 0.0
    for start, end in windows:
        s, e = max(start, t0), min(end, t1)
        if e > s:
            covered += e - s
    return 1.0 - covered / T_valid


def _iei_censored_mask(
    event_ts: np.ndarray, *, blind: Sequence[tuple[float, float]]
) -> np.ndarray:
    """For each gap `(event_ts[i], event_ts[i+1])` of the sorted `event_ts`,
    True when it overlaps a blind window, so that its IEI is censored.
    """
    n_iei = len(event_ts) - 1
    if n_iei <= 0:
        return np.zeros(0, dtype=bool)
    iei_start = event_ts[:-1]
    iei_end = event_ts[1:]
    if not blind:
        return np.zeros(n_iei, dtype=bool)
    starts = np.array([w[0] for w in blind])
    ends = np.array([w[1] for w in blind])
    # The windows are sorted and disjoint, so if any window overlaps a gap,
    # the last one that starts before the gap ends does.
    idx = np.searchsorted(starts, iei_end, side="left") - 1
    valid = idx >= 0
    idx_clipped = np.clip(idx, 0, len(starts) - 1)
    return valid & (ends[idx_clipped] > iei_start) & (starts[idx_clipped] < iei_end)


def _bin_fully_observable_mask(edges: np.ndarray, blind: Sequence[tuple[float, float]]) -> np.ndarray:
    """True for each bin `[edges[i], edges[i+1])` that overlaps no blind
    window. The masked Fano factor uses only these bins; the others are
    excluded and counted, never rescaled.
    """
    n_bins = len(edges) - 1
    observable = np.ones(n_bins, dtype=bool)
    if not blind:
        return observable
    j = 0
    n_w = len(blind)
    for i in range(n_bins):
        b_start, b_end = edges[i], edges[i + 1]
        while j < n_w and blind[j][1] <= b_start:
            j += 1
        k = j
        while k < n_w and blind[k][0] < b_end:
            observable[i] = False
            k += 1
    return observable


# Branching ratio (mrestimator)


@dataclass(frozen=True)
class BranchingResult:
    m: float | None
    b: float | None
    tau: float | None
    case: str
    rejected_tests: list[str] = field(default_factory=list)
    rk_steps: np.ndarray = field(default_factory=lambda: np.empty(0))
    rk_coefficients: np.ndarray = field(default_factory=lambda: np.empty(0))
    rk_fit_offset: np.ndarray = field(default_factory=lambda: np.empty(0))
    """`rk_steps` and `rk_coefficients` are the observed r_k curve,
    k = 1..k_max, and `rk_fit_offset` the exponential fit with offset at the
    same steps. They are saved because s06 draws the curve and its residual
    from saved output and does not call mrestimator."""


def _mre_fit(rk: Any, fitfunc: Any) -> Any:
    """`mre.fit` with its search warnings silenced: on a noisy or nearly flat
    r_k, `curve_fit` tries tau values that overflow `exp()`, which says
    nothing about the result. `branching_ratio` still checks the convergence
    and the tau of the fit.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", OptimizeWarning)
        return mre.fit(rk, fitfunc=fitfunc)


_READOUT_FITFUNCS = frozenset({"exponential", "exponential_offset"})
"""Fits of `branching_ratio` from which m, b and tau can be read."""


def branching_ratio(
    activity: Sequence[float], *, dt_ms: float, k_max: int, readout_fitfunc: str, validity: dict[str, Any]
) -> BranchingResult:
    """Multistep regression estimate of the branching ratio (Wilting &
    Priesemann 2018, through mrestimator) from `activity`, the bin counts of
    the whole analysis window, with the stationarymean method. Applies the
    five validity tests of their Supplementary Note 5 and the cases of their
    Supplementary Table 1, checked in the order A, B, C, D (design.yaml
    `neural.branching`). `H_rbar_le0` and `H_q1_eq0` identify
    Poisson-compatible count statistics, case D, where m is 0. tau is
    defined only in case A with 0 < m_hat < 1.

    m, b and tau are read from the fit named by `readout_fitfunc`
    (design.yaml `neural.branching.readout_fitfunc`), and a name with no m
    to read raises `ValueError`. `validity` holds the thresholds of the
    tests (design.yaml `neural.branching.validity_tests_note5`).

    The phase is not estimable, with the reason as the only entry of
    `rejected_tests`, when the activity has zero variance
    (`zero_variance_activity`) or a fit does not converge
    (`fit_not_converged`). H_tau needs a positive tau from both exponential
    fits. When one is missing or <= 0, the phase is in case B if H_offset or
    H_lin fires, with H_tau not in `rejected_tests`, and otherwise not
    estimable (`tau_unresolved`).
    """
    if readout_fitfunc not in _READOUT_FITFUNCS:
        raise ValueError(
            f"readout_fitfunc={readout_fitfunc!r}: m, b and tau can be read only from "
            f"{sorted(_READOUT_FITFUNCS)}."
        )
    arr = np.asarray(activity, dtype=float)

    # Activity with zero variance, a silent phase for example, still gets a
    # row, but stationarymean divides by its variance. It is not case D
    # either, which needs r_k to test, so it is a case of its own, and the
    # contrast of s05 is NA, as for cases B and C.
    if np.var(arr) == 0:
        return BranchingResult(m=None, b=None, tau=None, case="not_estimable", rejected_tests=["zero_variance_activity"])

    # stationarymean, written out for design.yaml `estimate_primary`, is
    # also what mrestimator chooses for a single trial.
    rk = mre.coefficients(arr, method="stationarymean", steps=(1, k_max), dt=dt_ms, dtunit="ms")

    fit_exp = _mre_fit(rk, mre.f_exponential)
    fit_off = _mre_fit(rk, mre.f_exponential_offset)
    fit_lin = _mre_fit(rk, mre.f_linear)

    # mrestimator returns a result with no ssres and tau = NaN when no fit
    # converges.
    if any(fit.ssres is None for fit in (fit_exp, fit_off, fit_lin)):
        return BranchingResult(m=None, b=None, tau=None, case="not_estimable", rejected_tests=["fit_not_converged"])
    ssr_exp, ssr_off, ssr_lin = fit_exp.ssres, fit_off.ssres, fit_lin.ssres
    tau_exp, tau_off = fit_exp.tau, fit_off.tau

    H_offset = bool(validity["H_offset_factor"] * ssr_off < ssr_exp)
    H_lin = bool(ssr_lin < ssr_exp)
    # On activity without memory the fits often end at tau <= 0 (`t > 0` is
    # also False for NaN).
    tau_resolved = all(t is not None and t > 0 for t in (tau_exp, tau_off))
    if not (tau_resolved or H_offset or H_lin):
        return BranchingResult(m=None, b=None, tau=None, case="not_estimable", rejected_tests=["tau_unresolved"])
    H_tau = tau_resolved and bool(abs(tau_exp - tau_off) / min(tau_exp, tau_off) > validity["H_tau_reldiff"])

    # H_rbar_le0: one-sided t-test of the fitted r_k, k=1..k_max, against 0
    # (Note 5: "we tested [...] if the slopes obtained from the data were
    # significantly larger than zero").
    _, p_rbar = stats.ttest_1samp(rk.coefficients, 0.0, alternative="greater")
    H_rbar_le0 = bool(p_rbar >= validity["H_rbar_le0_p"])

    # H_q1_eq0: two-sided test of q1, the slope of the regression of r_k on k
    # used for H_lin (Note 5: "we assured that the r_k did not show a
    # systematic trend, i.e. that linear regression of r_k as a function of
    # k [...] yielded slope zero"), not a lag-1 regression of the activity.
    _, _, _, p_q1, _ = stats.linregress(rk.steps, rk.coefficients)
    H_q1_eq0 = bool(p_q1 >= validity["H_q1_eq0_p"])

    rejected = [
        name
        for name, positive in (
            ("H_offset", H_offset),
            ("H_tau", H_tau),
            ("H_lin", H_lin),
            ("H_rbar_le0", H_rbar_le0),
            ("H_q1_eq0", H_q1_eq0),
        )
        if positive
    ]

    # popt is [tau, A, O] for f_exponential_offset(k, tau, A, O) =
    # |A|*exp(-k/tau) + O, and [tau, A] for f_exponential. b, the amplitude
    # of r_k = b*m^k, is |A| at index 1, not the offset O at index -1. The
    # model uses |A|, so the sign of popt[1] is not identified, hence abs().
    fit_readout = {"exponential": fit_exp, "exponential_offset": fit_off}[readout_fitfunc]
    b = abs(float(fit_readout.popt[1]))
    m_hat = float(fit_readout.mre)

    if not (H_offset or H_tau or H_lin or H_rbar_le0):
        case = "A"
        m = m_hat
        tau = float(fit_readout.tau) if 0.0 < m_hat < 1.0 else None
    elif H_offset or H_tau or H_lin:
        case = "B"
        m = m_hat
        tau = None
    elif H_rbar_le0 and not H_q1_eq0:
        case = "C"
        m = m_hat
        tau = None
    else:
        case = "D"
        m = 0.0
        tau = None

    fitted_offset_curve = fit_off.fitfunc(rk.steps * fit_off.dt, *fit_off.popt)
    return BranchingResult(
        m=m, b=b, tau=tau, case=case, rejected_tests=rejected,
        rk_steps=np.asarray(rk.steps, dtype=float),
        rk_coefficients=np.asarray(rk.coefficients, dtype=float),
        rk_fit_offset=np.asarray(fitted_offset_curve, dtype=float),
    )


def branching_tau_na_reason(branching: BranchingResult) -> str | None:
    """The reason of every NA `branching_tau`, as `_branching_case_reason`
    does in s05_stats.py. tau is defined only in case A, and even there it
    is undefined when m_hat falls outside the open unit interval."""
    if branching.tau is not None:
        return None
    if branching.case == "not_estimable":
        return branching.rejected_tests[0]
    if branching.case != "A":
        return "case_not_a"
    return "m_hat_outside_unit_interval"


@dataclass(frozen=True)
class EpochDiagnostics:
    """Branching-ratio diagnostic on the epochs of a phase (design.yaml
    `neural.branching.epochs_300s_role`), not the estimate, which is the
    whole-window fit of `branching_ratio`."""

    steps: np.ndarray
    rk_ts: np.ndarray
    rk_sm: np.ndarray
    m_ts: float | None
    m_sm: float | None


def branching_epoch_diagnostics(epoch_counts: Sequence[Sequence[float]], *, dt_ms: float, k_max: int) -> EpochDiagnostics | None:
    """Stack the epochs of one phase as trials, compute r_k with the
    `trialseparated` and the `stationarymean` method and fit the exponential
    with offset to each. mrestimator's documentation says to "compare
    results from both methods. If they agree, trials should be long
    enough." No agreement threshold is declared, so `m_ts` and `m_sm` are
    reported as they are.

    `epoch_counts` holds the bin counts of each epoch, in order, from
    `_epoch_bin_counts`. Returns None when an epoch has zero variance.
    """
    data = np.asarray(epoch_counts, dtype=float)
    if np.var(data, axis=1).min() == 0:
        # trialseparated divides by the variance of each epoch, so one
        # silent epoch leaves r_k undefined: there is no diagnostic.
        return None
    rk_ts = mre.coefficients(data, method="trialseparated", steps=(1, k_max), dt=dt_ms, dtunit="ms")
    rk_sm = mre.coefficients(data, method="stationarymean", steps=(1, k_max), dt=dt_ms, dtunit="ms")
    fit_ts = _mre_fit(rk_ts, mre.f_exponential_offset)
    fit_sm = _mre_fit(rk_sm, mre.f_exponential_offset)
    return EpochDiagnostics(
        steps=np.asarray(rk_ts.steps, dtype=float),
        rk_ts=np.asarray(rk_ts.coefficients, dtype=float),
        rk_sm=np.asarray(rk_sm.coefficients, dtype=float),
        m_ts=float(fit_ts.mre) if fit_ts.mre is not None else None,
        m_sm=float(fit_sm.mre) if fit_sm.mre is not None else None,
    )


# event_rate


def event_rate(events: dict[int, Sequence[float]], T_valid: float, *, n_channels: int) -> float:
    """r_bar = (1/n_channels) * sum_c n_c / T_valid, the mean rate per
    measuring electrode. It is descriptive and not tested (design.yaml
    `neural.event_rate.role`): s05 summarises it in
    diagnostics/event_rate_descriptive.csv, not in results.csv.
    """
    total = sum(len(ts) for ts in events.values())
    return (total / n_channels) / T_valid


# Electrode roles relative to the assigned wiring: descriptive series only,
# no association test.


def _folder_utc_from_path(path: str) -> str:
    """The `folder_utc` of an `.h5` file, the name of its parent folder, as
    in s01_extract `_folder_utc_from_path`."""
    return Path(path).parent.name


def load_electrode_role_map(
    session_meta_path: Path, *, measuring_ids: Sequence[int]
) -> dict[str, dict[int, str]]:
    """`folder_utc -> {channel_id: role}` for every measuring electrode, the
    role being `motor_up`, `motor_down`, `sensory` or `unassigned`, from the
    `up_electrodes`, `down_electrodes` and `sensory_electrodes` of each
    file's `attrs["application"]` in session_meta.json.

    The map is read for each file (design.yaml `motor.regions_from`), since
    it can differ between sessions. An electrode in none of the three lists
    is `unassigned`. A missing list, an electrode in two lists or two files
    of one session with different maps stop the run.
    """
    session_meta = json.loads(Path(session_meta_path).read_text(encoding="utf-8"))
    measuring = set(measuring_ids)
    out: dict[str, dict[int, str]] = {}
    for path_key, entry in session_meta.items():
        folder_utc = _folder_utc_from_path(path_key)
        application = entry["attrs"]["application"]
        up = set(application["up_electrodes"])
        down = set(application["down_electrodes"])
        sensory = set(application["sensory_electrodes"])
        if up & down or up & sensory or down & sensory:
            raise ValueError(f"{path_key}: an electrode is in two of the up, down and sensory lists.")
        role_by_channel: dict[int, str] = {}
        for ch in measuring:
            if ch in down:
                role_by_channel[ch] = "motor_down"
            elif ch in up:
                role_by_channel[ch] = "motor_up"
            elif ch in sensory:
                role_by_channel[ch] = "sensory"
            else:
                role_by_channel[ch] = "unassigned"
        if folder_utc in out and out[folder_utc] != role_by_channel:
            raise ValueError(f"{folder_utc}: the files of this session have different electrode maps.")
        out[folder_utc] = role_by_channel
    return out


def assemble_electrode_role_rates(
    events: pd.DataFrame,
    *,
    expected_identities: Sequence[dict[str, Any]],
    role_map: dict[str, dict[int, str]],
    measuring_ids: Sequence[int],
    known_silent_ids: Sequence[int],
    T_valid_s: float,
) -> pd.DataFrame:
    """The rows of electrode_role_rates.csv, one per phase of
    `expected_identities` and electrode of `measuring_ids`, with or without
    events. `known_silent` marks the electrodes of `known_silent_ids`
    (design.yaml `neural.channels.known_silent_ids`). A session missing from
    `role_map` stops the run.

    `events` must already be cut to `[t0, t0 + T_valid_s)` of each phase, the
    window of every neural estimator. The caller does it.
    """
    identity_cols = ["folder_utc", "measure_id", "phase", "phase_ordinal", "physical_execution_id"]
    events_by_key = {key: group for key, group in events.groupby(identity_cols, sort=False, dropna=False)}
    empty = events.iloc[0:0]
    known_silent = set(known_silent_ids)

    rows: list[dict[str, Any]] = []
    for identity in expected_identities:
        key = tuple(identity[col] for col in identity_cols)
        group = events_by_key.get(key, empty)
        counts = group["channel"].value_counts()
        total_phase_events = int(counts.sum())
        role_by_channel = role_map[identity["folder_utc"]]
        for ch in measuring_ids:
            n = int(counts.get(ch, 0))
            rows.append(
                {
                    **identity,
                    "channel": ch,
                    "role": role_by_channel[ch],
                    "known_silent": ch in known_silent,
                    "n_events": n,
                    "T_valid_s": T_valid_s,
                    "rate_hz": (n / T_valid_s) if T_valid_s > 0 else float("nan"),
                    "share_of_phase_total": (n / total_phase_events) if total_phase_events > 0 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def electrode_role_summary(role_rates: pd.DataFrame, *, nominal_denominator: int) -> pd.DataFrame:
    """One row per phase of `role_rates`, with the share of its events in
    each role and the array-wide rate. `motor_share` counts motor_up and
    motor_down together, and the rate is defined as `event_rate` with
    design.yaml `neural.channels.nominal_denominator`. The shares are NaN
    with no event.
    """
    identity_cols = ["folder_utc", "measure_id", "phase", "phase_ordinal", "physical_execution_id"]
    rows: list[dict[str, Any]] = []
    for key, group in role_rates.groupby(identity_cols, sort=False, dropna=False):
        identity = dict(zip(identity_cols, key))
        total = int(group["n_events"].sum())
        T_valid = float(group["T_valid_s"].iloc[0])
        by_role = group.groupby("role")["n_events"].sum()
        motor = int(by_role.get("motor_up", 0)) + int(by_role.get("motor_down", 0))
        sensory = int(by_role.get("sensory", 0))
        unassigned = int(by_role.get("unassigned", 0))
        rows.append(
            {
                **identity,
                "n_events_total": total,
                "motor_share": (motor / total) if total > 0 else float("nan"),
                "sensory_share": (sensory / total) if total > 0 else float("nan"),
                "unassigned_share": (unassigned / total) if total > 0 else float("nan"),
                "array_wide_rate_hz": (total / nominal_denominator) / T_valid if T_valid > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# main(): no command-line arguments; the files on disk are the only hand-off
# between stages.


def _bin_edges(t0: float, t1: float, bin_s: float) -> np.ndarray:
    """Edges of fixed-width bins over [t0, t1), without an incomplete last
    bin. `_bin_counts` and `_fano_observable_bins` both use them, so the
    counts and the mask share one grid.

    The number of bins is `(t1 - t0) // bin_s` in floating point, so at some
    widths a complete last bin is left out (2700.0 // 0.1 == 26999.0, see
    CODEBOOK.md).
    """
    n_bins = int((t1 - t0) // bin_s)
    if n_bins <= 0:
        return np.zeros(1, dtype=float)  # one "edge", zero bins
    return t0 + np.arange(n_bins + 1) * bin_s


def _bin_counts(events_by_channel: dict[int, Sequence[float]], *, t0: float, t1: float, bin_s: float) -> np.ndarray:
    """Events pooled over the electrodes, counted in the bins of `_bin_edges`
    (fano and branching_ratio use complete bins only)."""
    edges = _bin_edges(t0, t1, bin_s)
    if len(edges) < 2:
        return np.zeros(0, dtype=float)
    all_ts = np.concatenate([np.asarray(ts, dtype=float) for ts in events_by_channel.values()]) if events_by_channel else np.array([])
    counts, _ = np.histogram(all_ts, bins=edges)
    return counts.astype(float)


def _fano_observable_bins(entry: dict, blind: Sequence[tuple[float, float]], *, bin_s: float) -> np.ndarray:
    """True for each Fano bin of width `bin_s` over `[t0, t0 + T_valid)` of
    `entry` that overlaps no blind window. Its mean, `estimator_support`,
    differs from `observable_fraction`, a fraction of time: one pulse
    excludes a whole bin but blanks only its blind window."""
    edges = _bin_edges(entry["t0"], entry["t0"] + entry["T_valid"], bin_s)
    return _bin_fully_observable_mask(edges, blind)


def _epoch_bin_counts(
    events_by_channel: dict[int, Sequence[float]], *, t0: float, epoch_s: float, bin_s: float, n_epochs: int
) -> np.ndarray:
    """Pooled events in `n_epochs` consecutive epochs of `epoch_s` from `t0`,
    each split into bins of `bin_s`, as an array of shape
    `(n_epochs, n_bins_per_epoch)`. Events after the last epoch are left
    out. One edge grid from `t0` serves all epochs, so that every epoch has
    the same number of bins whatever the rounding at the magnitude of `t0`.
    """
    n_bins_per_epoch = round(epoch_s / bin_s)
    n_bins_total = n_epochs * n_bins_per_epoch
    edges = t0 + np.arange(n_bins_total + 1) * bin_s
    all_ts = np.concatenate([np.asarray(ts, dtype=float) for ts in events_by_channel.values()]) if events_by_channel else np.array([])
    counts, _ = np.histogram(all_ts, bins=edges)
    return counts.reshape(n_epochs, n_bins_per_epoch).astype(float)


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
    """Run as `python cl1/s04_neural.py`, with no arguments, after
    s01_extract.py has written manifest.parquet, events.parquet,
    stims.parquet, ticks.parquet and session_meta.json, and s02_behaviour.py
    has written long.csv. Stops if long.csv already holds the neural rows of
    an earlier run.
    """
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    neural = design["neural"]
    burst_cfg = neural["burst_logIEI"]
    smoothing_cfg = burst_cfg["smoothing"]
    net_cfg = burst_cfg["network_burst"]
    burst_rule = {"min_events_burst": burst_cfg["min_events_burst"], "core_iei_ms": burst_cfg["core_iei_ms"]}
    # These keys name rules implemented one way only, in `_lowess_wls`,
    # `channel_bursts` and `network_bursts`. They are checked so that
    # design.yaml cannot drift from the code.
    if (smoothing_cfg["method"], smoothing_cfg["degree"], smoothing_cfg["robust_iterations"]) != ("lowess_wls", 1, 0):
        raise RuntimeError(
            f"design.yaml neural.burst_logIEI.smoothing={smoothing_cfg!r}: only lowess_wls of degree 1 "
            "with no robustness iterations (MATLAB 'lowess', not 'rlowess') is implemented."
        )
    if burst_cfg["two_threshold_rule"] is not True:
        raise RuntimeError(
            f"design.yaml neural.burst_logIEI.two_threshold_rule={burst_cfg['two_threshold_rule']!r}: "
            "only the two-threshold rule is implemented."
        )
    if burst_cfg["merge_policy"] != "consecutive_gaps_below_IEIth":
        raise RuntimeError(
            f"design.yaml neural.burst_logIEI.merge_policy={burst_cfg['merge_policy']!r} "
            "is not a recognised policy -- only 'consecutive_gaps_below_IEIth' "
            "is implemented."
        )
    if net_cfg["overlap_check"] != "stop_on_overlap":
        raise RuntimeError(
            f"design.yaml neural.burst_logIEI.network_burst.overlap_check="
            f"{net_cfg['overlap_check']!r} is not a recognised policy -- only "
            "'stop_on_overlap' is implemented."
        )
    fano_cfg = neural["fano"]
    branching_cfg = neural["branching"]
    # `branching_ratio` fits f_exponential, f_exponential_offset and
    # f_linear, so another list stops here.
    if list(branching_cfg["fitfuncs"]) != ["exponential", "exponential_offset", "linear"]:
        raise RuntimeError(
            "s04_neural: design.yaml neural.branching.fitfuncs="
            f"{branching_cfg['fitfuncs']!r}; this module implements exactly "
            "['exponential', 'exponential_offset', 'linear'] (Wilting & "
            "Priesemann 2018, Supplementary Note 5)."
        )
    readout_fitfunc = branching_cfg["readout_fitfunc"]
    if readout_fitfunc not in branching_cfg["fitfuncs"] or readout_fitfunc not in _READOUT_FITFUNCS:
        raise RuntimeError(
            f"s04_neural: design.yaml neural.branching.readout_fitfunc={readout_fitfunc!r} must be one of "
            f"the declared fitfuncs that yield m: {[f for f in branching_cfg['fitfuncs'] if f in _READOUT_FITFUNCS]}."
        )
    validity = branching_cfg["validity_tests_note5"]
    if validity["H_lin"] != "SSR_lin < SSR_exp":
        raise RuntimeError(
            f"s04_neural: design.yaml neural.branching.validity_tests_note5.H_lin={validity['H_lin']!r}, "
            "but branching_ratio implements 'SSR_lin < SSR_exp'."
        )
    mask_cfg = design["mask"]
    # The explicit list of measuring electrodes, not `range(59)`, which
    # would give 0..58 and drop electrodes 59-62.
    measuring_ids = neural["channels"]["measuring_ids"]
    n_channels = neural["channels"]["nominal_denominator"]
    spatial_min_primary = round(net_cfg["spatial_min_frac"] * n_channels)
    spatial_min_sens = net_cfg["spatial_min_sens_channels"]

    events = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "events.parquet")
    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)
    ticks = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "ticks.parquet", columns=["folder_utc", "phase", "timestamp_s"])
    stims = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "stims.parquet", columns=["folder_utc", "phase", "timestamp_s"])
    long_df = pd.read_csv(_DEFAULT_OUTPUT_DIR / "long.csv", float_precision="round_trip")
    if long_df["metric"].isin(["burst_rate", "event_rate", "fano", "branching_m"]).any():
        raise RuntimeError(
            "s04_neural: long.csv already holds the neural rows of an earlier s04 run; "
            "start again from an empty cl1/output/ (run_pipeline.sh)."
        )

    # Stimuli per (folder_utc, phase). REST has none of its own and is
    # masked with those of G1 and of G2 (below).
    stims_by_key: dict[tuple[str, str], list[float]] = {
        key: g["timestamp_s"].tolist() for key, g in stims.groupby(["folder_utc", "phase"])
    }

    # First gamestate tick per (folder_utc, phase): every phase window is
    # anchored there, never at the first neural event. s01 reconciles each
    # table on its own range, so events and ticks share one clock.
    t0_by_key = ticks.groupby(["folder_utc", "phase"])["timestamp_s"].min()

    epoch_s = design["windows"]["epoch_s"]
    # The neural estimators use the window of the behaviour,
    # [0, analysis_window_s) from t0, not the whole phase: the tail enters no
    # neural estimator, the calibration included. T_valid is the same for
    # every phase.
    T_valid = float(design["windows"]["analysis_window_s"])

    long_rows: list[dict[str, Any]] = []
    mr_rows: list[dict[str, Any]] = []
    mr_rk_rows: list[dict[str, Any]] = []
    logiei_rows: list[dict[str, Any]] = []
    network_burst_calibration_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    masked_rows: list[dict[str, Any]] = []
    observability_rows: list[dict[str, Any]] = []

    manifest_by_key = manifest.set_index(["folder_utc", "phase"])

    # The phases of manifest.parquet drive both loops, not the groups of
    # events.parquet, so a phase with no event still gets its rows through
    # the NA rules. s01 `build_manifest` checks the three phases of each
    # session.
    _empty_events = events.iloc[0:0]
    events_by_session = {folder_utc: g for folder_utc, g in events.groupby("folder_utc", sort=False)}

    for folder_utc in sorted(manifest["folder_utc"].unique()):
        session_events = events_by_session.get(folder_utc, _empty_events)
        phases = {phase: g for phase, g in session_events.groupby("phase", sort=False)}

        # Every phase is cut to [t0, t0 + T_valid) before any computation,
        # the REST calibration included.
        for _phase_name, _phase_events in list(phases.items()):
            _key = (folder_utc, _phase_name)
            if _key in t0_by_key.index:
                _t0 = float(t0_by_key.loc[_key])
                phases[_phase_name] = _phase_events[
                    (_phase_events["timestamp_s"] >= _t0)
                    & (_phase_events["timestamp_s"] < _t0 + T_valid)
                ]
        rest_events = phases.get("REST", _empty_events)

        # Every measuring electrode gets a key, also with no REST event:
        # `.groupby("channel")` alone would drop its row from
        # neural_logiei_distributions.csv. `logiei_thresholds` makes it not
        # eligible.
        rest_events_by_channel = {
            int(ch): grp["timestamp_s"].tolist() for ch, grp in rest_events.groupby("channel")
        }
        rest_by_channel: dict[int, list[float]] = {
            ch: rest_events_by_channel.get(ch, []) for ch in measuring_ids
        }
        ieith_c, void_c, eligible = logiei_thresholds(
            rest_by_channel,
            bin_width_log10=burst_cfg["hist_bin_width_log10"],
            span_bins=smoothing_cfg["span_bins"],
            peak_min_distance_bins=burst_cfg["peak_min_distance_bins"],
            intra_burst_peak_max_ms=burst_cfg["intra_burst_peak_max_ms"],
            void_min=burst_cfg["void_min"],
            ieith_exclusion_ms=burst_cfg["exclusion_triggers"]["IEIth_gt_ms"],
            round_decimals=smoothing_cfg["round_decimals"],
        )
        n_eligible = len(eligible)

        # All electrodes, not only the eligible ones, so that the reason of
        # each exclusion can be read.
        for channel in ieith_c:
            logiei_rows.append(
                {
                    "folder_utc": folder_utc,
                    "channel": channel,
                    "IEIth_ms": ieith_c[channel],
                    "void": void_c[channel],
                    "eligible": channel in eligible,
                }
            )

        rest_channel_bursts = {
            ch: channel_bursts(rest_by_channel[ch], ieith_c[ch], channel=ch, **burst_rule)
            for ch in eligible
        }
        rest_ibei_ms = np.diff(
            sorted(cb.t_start * 1000.0 for bursts_ in rest_channel_bursts.values() for cb in bursts_)
        )
        ibeith_ms, ibeith_void = (
            _adaptive_log_threshold(
                rest_ibei_ms,
                bin_width_log10=burst_cfg["hist_bin_width_log10"],
                span_bins=smoothing_cfg["span_bins"],
                peak_min_distance_bins=burst_cfg["peak_min_distance_bins"],
                void_min=burst_cfg["void_min"],
                round_decimals=smoothing_cfg["round_decimals"],
            )
            if len(rest_ibei_ms) >= 2
            else (None, None)
        )

        # diagnostics/neural_network_burst_calibration.csv: one row per
        # session, keyed by its REST measure_id, since the threshold comes
        # from the IBeIs of REST only (design.yaml `calibration`).
        if ibeith_ms is not None:
            calibration_na_reason, calibration_void = None, ibeith_void
        else:
            calibration_na_reason, calibration_void = _ibeith_calibration_diagnosis(
                rest_ibei_ms,
                bin_width_log10=burst_cfg["hist_bin_width_log10"],
                span_bins=smoothing_cfg["span_bins"],
                peak_min_distance_bins=burst_cfg["peak_min_distance_bins"],
                void_min=burst_cfg["void_min"],
                round_decimals=smoothing_cfg["round_decimals"],
            )
        network_burst_calibration_rows.append(
            {
                "measure_id": manifest_by_key.loc[(folder_utc, "REST"), "measure_id"],
                "n_eligible": n_eligible,
                "IBeIth_ms": ibeith_ms,
                "void": calibration_void,
                "na_reason": calibration_na_reason,
            }
        )

        # Kept per phase, REST included, for the masked sensitivity after the
        # loop.
        phase_data: dict[str, dict[str, Any]] = {}

        expected_phases = manifest.loc[manifest["folder_utc"] == folder_utc, "phase"].tolist()
        for phase in expected_phases:
            key = (folder_utc, phase)
            phase_events = phases.get(phase, _empty_events)  # already cut to [t0, t0+T_valid) above
            # The identity comes from the manifest, not `phase_events.iloc[0]`:
            # a phase with no neural event has no row to read it from, and
            # it still needs its long.csv rows.
            identity = {
                "folder_utc": folder_utc,
                "phase": phase,
                "measure_id": manifest_by_key.loc[key, "measure_id"],
                "phase_ordinal": manifest_by_key.loc[key, "phase_ordinal"],
                "physical_execution_id": manifest_by_key.loc[key, "physical_execution_id"],
            }
            if key not in t0_by_key.index:
                raise ValueError(
                    f"s04_neural: no gamestate ticks for {key} in ticks.parquet "
                    "-- cannot anchor the phase window, which starts at the "
                    "first gamestate tick, never at a neural event."
                )
            t0_phase = float(t0_by_key.loc[key])

            phase_by_channel: dict[int, list[float]] = {
                int(ch): grp["timestamp_s"].tolist() for ch, grp in phase_events.groupby("channel")
            }
            all_channel_events = {ch: phase_by_channel.get(ch, []) for ch in measuring_ids}

            eligible_events = {ch: phase_by_channel.get(ch, []) for ch in eligible}
            eligible_bursts = {
                ch: channel_bursts(ts, ieith_c[ch], channel=ch, **burst_rule)
                for ch, ts in eligible_events.items()
            }
            nb = network_bursts(eligible_bursts, IBeIth_ms=ibeith_ms, spatial_min_channels=spatial_min_primary)

            phase_data[phase] = {
                "t0": t0_phase,
                "T_valid": T_valid,
                "eligible_events": eligible_events,
                "all_channel_events": all_channel_events,
                "stims": stims_by_key.get((folder_utc, phase), []),
                "identity": identity,
            }
            br = burst_rate(nb, T_valid, n_eligible=n_eligible, spatial_min=spatial_min_primary)
            bp = burst_participation(nb, n_eligible=n_eligible, spatial_min=spatial_min_primary)
            na_reason = network_burst_na_reason(nb, n_eligible=n_eligible, spatial_min=spatial_min_primary)

            counts_1s = _bin_counts(all_channel_events, t0=t0_phase, t1=t0_phase + T_valid, bin_s=fano_cfg["bin_s"])
            F, c_bar, n_bin, zero_bin_fraction = fano(counts_1s, ddof=fano_cfg["ddof"])

            er = event_rate(all_channel_events, T_valid, n_channels=n_channels)

            k_max_primary = branching_cfg["k_max_by_bin"][branching_cfg["bin_ms"]]
            counts_50ms = _bin_counts(all_channel_events, t0=t0_phase, t1=t0_phase + T_valid, bin_s=branching_cfg["bin_ms"] / 1000.0)
            branching = branching_ratio(
                counts_50ms, dt_ms=branching_cfg["bin_ms"], k_max=k_max_primary, readout_fitfunc=readout_fitfunc,
                validity=validity,
            )

            # Epoch diagnostic (design.yaml `epochs_300s_role`). n_epochs is
            # the same for every phase, since T_valid is fixed.
            epoch_diag: EpochDiagnostics | None = None
            n_epochs = int(T_valid // epoch_s)
            if n_epochs >= 2:  # trialseparated/stationarymean need >1 trial
                epoch_counts = _epoch_bin_counts(
                    all_channel_events, t0=t0_phase, epoch_s=epoch_s,
                    bin_s=branching_cfg["bin_ms"] / 1000.0, n_epochs=n_epochs,
                )
                epoch_diag = branching_epoch_diagnostics(
                    epoch_counts, dt_ms=branching_cfg["bin_ms"], k_max=k_max_primary
                )

            mr_rows.append(
                {**identity, "case_table1": branching.case, "rejected_tests": ";".join(branching.rejected_tests),
                 "m": branching.m, "b": branching.b, "tau": branching.tau,
                 "m_ts_epoch": epoch_diag.m_ts if epoch_diag is not None else None,
                 "m_sm_epoch": epoch_diag.m_sm if epoch_diag is not None else None}
            )
            for i, k in enumerate(branching.rk_steps):
                mr_rk_rows.append(
                    {
                        **identity, "k": float(k),
                        "rk_full": float(branching.rk_coefficients[i]),
                        "rk_full_fit_offset": float(branching.rk_fit_offset[i]),
                        "rk_ts_epoch": float(epoch_diag.rk_ts[i]) if epoch_diag is not None else None,
                        "rk_sm_epoch": float(epoch_diag.rk_sm[i]) if epoch_diag is not None else None,
                    }
                )

            def _row(metric: str, value: float | None, **extra: Any) -> dict[str, Any]:
                # Every long.csv row carries T_valid_s, the same constant for
                # every phase and estimator.
                return {**identity, "window": "full", "metric": metric, "value": value, "T_valid_s": T_valid, **extra}

            long_rows.append(_row("burst_rate", br, n_eligible=n_eligible, na_reason=na_reason if br is None else None))
            long_rows.append(_row("burst_participation", bp, n_eligible=n_eligible, na_reason=na_reason if bp is None else None))
            long_rows.append(_row("fano", F, C_bar=c_bar, n_bin=n_bin, zero_bin_fraction=zero_bin_fraction))
            long_rows.append(_row("event_rate", er))
            long_rows.append(_row("branching_m", branching.m, case_table1=branching.case))
            long_rows.append(
                _row(
                    "branching_tau", branching.tau, case_table1=branching.case,
                    na_reason=branching_tau_na_reason(branching),
                )
            )

            # The sensitivities (design.yaml fano.sens_bin_s,
            # branching.sens_bin_ms, network_burst.spatial_min_sens_channels).
            counts_250ms = _bin_counts(all_channel_events, t0=t0_phase, t1=t0_phase + T_valid, bin_s=fano_cfg["sens_bin_s"])
            F_sens, c_bar_sens, n_bin_sens, zero_bin_fraction_sens = fano(counts_250ms, ddof=fano_cfg["ddof"])
            counts_100ms = _bin_counts(all_channel_events, t0=t0_phase, t1=t0_phase + T_valid, bin_s=branching_cfg["sens_bin_ms"] / 1000.0)
            k_max_sens = branching_cfg["k_max_by_bin"][branching_cfg["sens_bin_ms"]]
            branching_sens = branching_ratio(
                counts_100ms, dt_ms=branching_cfg["sens_bin_ms"], k_max=k_max_sens, readout_fitfunc=readout_fitfunc,
                validity=validity,
            )
            nb_5ch = network_bursts(eligible_bursts, IBeIth_ms=ibeith_ms, spatial_min_channels=spatial_min_sens)
            br_5ch = burst_rate(nb_5ch, T_valid, n_eligible=n_eligible, spatial_min=spatial_min_sens)
            bp_5ch = burst_participation(nb_5ch, n_eligible=n_eligible, spatial_min=spatial_min_sens)
            na_reason_5ch = network_burst_na_reason(nb_5ch, n_eligible=n_eligible, spatial_min=spatial_min_sens)
            sens_rows.append(
                {
                    **identity,
                    "fano_250ms": F_sens,
                    "fano_250ms_C_bar": c_bar_sens,
                    "fano_250ms_n_bin": n_bin_sens,
                    "fano_250ms_zero_bin_fraction": zero_bin_fraction_sens,
                    "branching_m_100ms": branching_sens.m,
                    "branching_tau_100ms": branching_sens.tau,
                    "branching_case_100ms": branching_sens.case,
                    "burst_rate_spatial5ch": br_5ch,
                    "burst_participation_spatial5ch": bp_5ch,
                    "burst_na_reason_spatial5ch": na_reason_5ch if (br_5ch is None or bp_5ch is None) else None,
                }
            )

        # Stimulation mask. It needs the three phases: G1 and G2 for their
        # blind windows, and REST, censored under each of them.
        if all(p in phase_data for p in ("G1", "REST", "G2")):
            g1, g2, rest = phase_data["G1"], phase_data["G2"], phase_data["REST"]
            blind_g1 = blind_windows(g1["stims"], b_det_ms=mask_cfg["b_det_ms"])
            blind_g2 = blind_windows(g2["stims"], b_det_ms=mask_cfg["b_det_ms"])

            blind_g1_on_rest = _translate_blind_windows(blind_g1, from_t0=g1["t0"], to_t0=rest["t0"])
            blind_g2_on_rest = _translate_blind_windows(blind_g2, from_t0=g2["t0"], to_t0=rest["t0"])

            # diagnostics/observability.csv. Only Fano has a bin-based
            # estimator_support: the burst metrics are censored by IEI
            # (n_iei_censored below), not by bin.
            mask_sources = {
                "G1": (g1, blind_g1, "G1"),
                "G2": (g2, blind_g2, "G2"),
                "REST_like_G1": (rest, blind_g1_on_rest, "REST"),
                "REST_like_G2": (rest, blind_g2_on_rest, "REST"),
            }
            obs_frac_by_mask_source: dict[str, float] = {}
            for mask_source, (entry, blind, phase_label) in mask_sources.items():
                obs_frac = observable_fraction(blind, t0=entry["t0"], t1=entry["t0"] + entry["T_valid"])
                obs_frac_by_mask_source[mask_source] = obs_frac
                for bin_s in (fano_cfg["bin_s"], fano_cfg["sens_bin_s"]):
                    observable_bins = _fano_observable_bins(entry, blind, bin_s=bin_s)
                    n_total = int(len(observable_bins))
                    n_used = int(np.sum(observable_bins))
                    observability_rows.append({
                        "session_id": folder_utc,
                        "phase": phase_label,
                        "mask_source": mask_source,
                        "estimator": "fano",
                        "bin_ms": round(bin_s * 1000),
                        "observable_fraction": obs_frac,
                        "estimator_support": (n_used / n_total) if n_total > 0 else None,
                    })
            obs_frac_g1 = obs_frac_by_mask_source["G1"]
            obs_frac_g2 = obs_frac_by_mask_source["G2"]

            def _masked_metrics(
                entry: dict[str, Any], blind: list[tuple[float, float]]
            ) -> tuple[float | None, float | None, float | None, int, int, int]:
                bursts_masked = {
                    ch: channel_bursts(ts, ieith_c[ch], channel=ch, **burst_rule, blind=blind)
                    for ch, ts in entry["eligible_events"].items()
                }
                nb_masked = network_bursts(bursts_masked, IBeIth_ms=ibeith_ms, spatial_min_channels=spatial_min_primary)
                br_masked = burst_rate(nb_masked, entry["T_valid"], n_eligible=n_eligible, spatial_min=spatial_min_primary)
                bp_masked = burst_participation(nb_masked, n_eligible=n_eligible, spatial_min=spatial_min_primary)

                observable_bins = _fano_observable_bins(entry, blind, bin_s=fano_cfg["bin_s"])
                counts = _bin_counts(entry["all_channel_events"], t0=entry["t0"], t1=entry["t0"] + entry["T_valid"], bin_s=fano_cfg["bin_s"])
                F_masked, _, _, _ = fano(counts[observable_bins], ddof=fano_cfg["ddof"])

                # The censored IEIs and the excluded Fano bins of each phase
                # are written out (design.yaml mask.persist_censored_counts).
                n_iei_censored = sum(
                    int(np.sum(_iei_censored_mask(np.sort(np.asarray(ts, dtype=float)), blind=blind)))
                    for ts in entry["eligible_events"].values()
                )
                n_fano_bins_excluded = int(np.sum(~observable_bins))
                return br_masked, bp_masked, F_masked, n_iei_censored, n_fano_bins_excluded, int(len(observable_bins))

            br_g1_m, bp_g1_m, F_g1_m, n_iei_g1, n_fano_g1, n_bin_g1 = _masked_metrics(g1, blind_g1)
            br_g2_m, bp_g2_m, F_g2_m, n_iei_g2, n_fano_g2, n_bin_g2 = _masked_metrics(g2, blind_g2)
            br_rg1_m, bp_rg1_m, F_rg1_m, n_iei_rg1, n_fano_rg1, n_bin_rg1 = _masked_metrics(rest, blind_g1_on_rest)  # REST_masked_like_G1
            br_rg2_m, bp_rg2_m, F_rg2_m, n_iei_rg2, n_fano_rg2, n_bin_rg2 = _masked_metrics(rest, blind_g2_on_rest)  # REST_masked_like_G2

            def _combine(a1: float | None, r1: float | None, a2: float | None, r2: float | None) -> float | None:
                # 0.5*[(G1-R_mG1)+(G2-R_mG2)]; NA if any component is NA.
                if a1 is None or r1 is None or a2 is None or r2 is None:
                    return None
                return 0.5 * ((a1 - r1) + (a2 - r2))

            masked_rows.append(
                {
                    "folder_utc": folder_utc,
                    "burst_rate_masked": _combine(br_g1_m, br_rg1_m, br_g2_m, br_rg2_m),
                    "burst_participation_masked": _combine(bp_g1_m, bp_rg1_m, bp_g2_m, bp_rg2_m),
                    "fano_masked": _combine(F_g1_m, F_rg1_m, F_g2_m, F_rg2_m),
                    "observable_fraction_G1": obs_frac_g1,
                    "observable_fraction_G2": obs_frac_g2,
                    "observable_fraction_REST_like_G1": obs_frac_by_mask_source["REST_like_G1"],
                    "observable_fraction_REST_like_G2": obs_frac_by_mask_source["REST_like_G2"],
                    "n_iei_censored_G1": n_iei_g1,
                    "n_iei_censored_G2": n_iei_g2,
                    "n_iei_censored_REST_like_G1": n_iei_rg1,
                    "n_iei_censored_REST_like_G2": n_iei_rg2,
                    "n_fano_bins_excluded_G1": n_fano_g1,
                    "n_fano_bins_total_G1": n_bin_g1,
                    "n_fano_bins_excluded_G2": n_fano_g2,
                    "n_fano_bins_total_G2": n_bin_g2,
                    "n_fano_bins_excluded_REST_like_G1": n_fano_rg1,
                    "n_fano_bins_total_REST_like_G1": n_bin_rg1,
                    "n_fano_bins_excluded_REST_like_G2": n_fano_rg2,
                    "n_fano_bins_total_REST_like_G2": n_bin_rg2,
                }
            )

        print(f"s04_neural: session {folder_utc} done (n_eligible={n_eligible}/{n_channels}).", flush=True)

    diagnostics_dir = _DEFAULT_OUTPUT_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    pd.concat([long_df, pd.DataFrame(long_rows)], ignore_index=True).to_csv(
        _DEFAULT_OUTPUT_DIR / "long.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(mr_rows).to_csv(diagnostics_dir / "neural_mr_coefficients.csv", index=False, lineterminator="\n")
    pd.DataFrame(mr_rk_rows).to_csv(diagnostics_dir / "neural_mr_rk_curves.csv", index=False, lineterminator="\n")
    pd.DataFrame(logiei_rows).to_csv(diagnostics_dir / "neural_logiei_distributions.csv", index=False, lineterminator="\n")
    pd.DataFrame(network_burst_calibration_rows).to_csv(
        diagnostics_dir / "neural_network_burst_calibration.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(sens_rows).to_csv(diagnostics_dir / "neural_sensitivities.csv", index=False, lineterminator="\n")
    pd.DataFrame(masked_rows).to_csv(diagnostics_dir / "neural_masked.csv", index=False, lineterminator="\n")
    pd.DataFrame(observability_rows).to_csv(diagnostics_dir / "observability.csv", index=False, lineterminator="\n")

    # Electrode roles relative to the assigned wiring, on events cut to the
    # same [t0, t0+T_valid) window as every other neural estimator. The cut
    # is made again here, on all events at once.
    events_with_t0 = events.merge(
        t0_by_key.rename("t0").reset_index(), on=["folder_utc", "phase"], how="left"
    )
    events_truncated = events_with_t0[
        (events_with_t0["timestamp_s"] >= events_with_t0["t0"])
        & (events_with_t0["timestamp_s"] < events_with_t0["t0"] + T_valid)
    ].drop(columns=["t0"])
    expected_identities = manifest[
        ["folder_utc", "measure_id", "phase", "phase_ordinal", "physical_execution_id"]
    ].to_dict("records")
    role_map = load_electrode_role_map(_DEFAULT_OUTPUT_DIR / "session_meta.json", measuring_ids=measuring_ids)
    role_rates = assemble_electrode_role_rates(
        events_truncated,
        expected_identities=expected_identities,
        role_map=role_map,
        measuring_ids=measuring_ids,
        known_silent_ids=neural["channels"]["known_silent_ids"],
        T_valid_s=T_valid,
    )
    role_rates.to_csv(diagnostics_dir / "electrode_role_rates.csv", index=False, lineterminator="\n")
    electrode_role_summary(role_rates, nominal_denominator=n_channels).to_csv(
        diagnostics_dir / "electrode_role_summary.csv", index=False, lineterminator="\n"
    )

    print(
        f"s04_neural: wrote {len(long_rows)} long.csv row(s) and 9 diagnostics file(s) to {diagnostics_dir}."
    )


if __name__ == "__main__":
    main()
