"""s09_posthoc - descriptive post hoc readings of the released tables.

Two families of values, each written as tables and a values table with the
columns of discussion_descriptives.csv: the detection profile after a
stimulation pulse (post_pulse_*) and the serve angle of every rally
(serve_angles_*). The stage runs after the 19 prespecified analyses and is
not one of them (design.yaml `posthoc.role`, checked by `run`). It does not
read or write results.csv or long.csv, and its values are counts and point
estimates, with no test and no confidence interval.

Reads manifest.parquet, events.parquet, stims.parquet, ticks.parquet,
game_events.parquet, rally_durations.csv, diagnostics/motor_control.csv and
design.yaml, and writes six tables to output/posthoc/ (CODEBOOK.md). The
analysis window of a phase is [t0, t0 + analysis_window_s), t0 being its
first tick in ticks.parquet. A stage does not import another, so
`_walsh_averages` is a copy of the one in s05_stats.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"
_POSTHOC_DIR_NAME = "posthoc"

_PHASES = ("G1", "REST", "G2")
_PHASE_KEYS = ["folder_utc", "measure_id", "phase"]
_VALUE_FIELDS = ["name", "value", "n", "source_file", "definition"]

_PULSE_SOURCE = "events.parquet;stims.parquet"
_SERVE_SOURCE = "ticks.parquet;game_events.parquet"
_EXPOSURE_CHUNK = 20_000

_BY_RALLY_COLUMNS = [
    "measure_id",
    "session_number",
    "phase",
    "rally_index",
    "is_first_serve",
    "t_start_rel_s",
    "in_window",
    "t_miss_s",
    "hits",
    "vy_px_per_tick",
    "theta_deg",
    "dtheta_deg",
    "drift_px_per_return",
    "in_band",
]


# Shared helpers


def _walsh_averages(d: np.ndarray) -> np.ndarray:
    """The n(n + 1)/2 Walsh averages (d_i + d_j)/2 with i <= j, sorted.
    s05, s08 and s09 each have their own copy."""
    n = len(d)
    i, j = np.triu_indices(n)
    return np.sort((d[i] + d[j]) / 2.0)


def hodges_lehmann_point(x: np.ndarray) -> float:
    """Hodges-Lehmann pseudomedian: the median of the Walsh averages of
    the finite values of `x`. Point estimate only."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        raise ValueError("Hodges-Lehmann estimate of an empty vector.")
    return float(np.median(_walsh_averages(x)))


def _plain(value: Any) -> Any:
    """numpy scalars as Python int or float, so a count stays an integer
    in the CSV and a measured quantity keeps its decimal point."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("a values table holds numbers or text, not booleans")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def value_row(name: str, value: Any, n: int, source: str, definition: str) -> dict[str, Any]:
    """One row of a values table. Pass a count as an int and a measured
    quantity as a float: the type is kept in the CSV."""
    return {"name": name, "value": value, "n": int(n), "source_file": source, "definition": definition}


def values_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """A values table whose value column keeps each row's own type."""
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate value names: {sorted({n for n in names if names.count(n) > 1})}")
    frame = pd.DataFrame(rows, columns=_VALUE_FIELDS)
    frame["value"] = pd.Series([_plain(r["value"]) for r in rows], dtype=object)
    return frame


def write_csv(table: pd.DataFrame, path: Path) -> None:
    """CSV with Unix line endings on every platform, so checksums agree."""
    table.to_csv(path, index=False, lineterminator="\n")


def session_number(measure_id: pd.Series) -> pd.Series:
    """Campaign number of a session from its measure_id (`pong_NNN` -> NNN)."""
    return measure_id.str[-3:].astype(int)


def phase_starts(output_dir: Path) -> pd.DataFrame:
    """First tick (t0) of every phase, reading ticks.parquet one row group
    at a time."""
    pf = pq.ParquetFile(output_dir / "ticks.parquet")
    columns = [*_PHASE_KEYS, "timestamp_s"]
    parts = [
        pf.read_row_group(i, columns=columns).to_pandas().groupby(_PHASE_KEYS, as_index=False)["timestamp_s"].min()
        for i in range(pf.num_row_groups)
    ]
    t0 = pd.concat(parts).groupby(_PHASE_KEYS, as_index=False)["timestamp_s"].min()
    return t0.rename(columns={"timestamp_s": "t0"})


# Detection profile after a stimulation pulse


def _ms_to_samples(ms: float, fs_hz: float) -> int:
    return round(ms * fs_hz / 1000)


def pulse_delay_counts_and_exposure(
    events: np.ndarray, pulses: np.ndarray, t0: float, t1: float, edges_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of the delays of `events` since the last pulse, and the
    time the phase spent at each delay inside [t0, t1). Both arrays are
    sorted timestamps in seconds."""
    n_bins = len(edges_s) - 1
    if len(pulses) == 0:
        return np.zeros(n_bins), np.zeros(n_bins)
    last = np.searchsorted(pulses, events, side="right") - 1
    ok = last >= 0
    counts, _ = np.histogram(events[ok] - pulses[last[ok]], bins=edges_s)
    starts, ends = pulses, np.append(pulses[1:], np.inf)
    lo = np.maximum(t0 - starts, 0.0)
    hi = np.minimum(ends, t1) - starts
    keep = hi > lo
    lo, hi = lo[keep], hi[keep]
    left, right = edges_s[:-1], edges_s[1:]
    exposure = np.zeros(n_bins)
    for j in range(0, len(lo), _EXPOSURE_CHUNK):
        lo_j, hi_j = lo[j : j + _EXPOSURE_CHUNK, None], hi[j : j + _EXPOSURE_CHUNK, None]
        overlap = np.minimum(right[None, :], hi_j) - np.maximum(left[None, :], lo_j)
        exposure += np.clip(overlap, 0.0, None).sum(axis=0)
    return counts.astype(float), exposure


def pulse_delays_in_samples(events: np.ndarray, pulses: np.ndarray, fs_hz: float) -> np.ndarray:
    """Delay of each event since the last pulse, in samples; events before
    the first pulse have no delay and are left out."""
    last = np.searchsorted(pulses, events, side="right") - 1
    ok = last >= 0
    return np.round((events[ok] - pulses[last[ok]]) * fs_hz).astype(int)


def events_per_sample(delays: np.ndarray, lo_ms: float, hi_ms: float, fs_hz: float) -> float:
    """Events with a delay in [lo_ms, hi_ms), per sample of that range."""
    lo, hi = _ms_to_samples(lo_ms, fs_hz), _ms_to_samples(hi_ms, fs_hz)
    return float(np.sum((delays >= lo) & (delays < hi)) / (hi - lo))


def first_jump_sample(hist: np.ndarray, search: tuple[int, int], lookback: int, jump: float) -> int | None:
    """First delay (samples) in [search[0], search[1]) whose count exceeds
    `jump` times the mean of the `lookback` samples before it."""
    for s in range(*search):
        if hist[s] > jump * hist[s - lookback : s].mean():
            return s
    return None


def _band_name(lo_ms: float, hi_ms: float) -> str:
    def fmt(x: float) -> str:
        return f"{x:g}".replace(".", "p")

    return f"relative_rate_{fmt(lo_ms)}_{fmt(hi_ms)}ms"


def post_pulse_profile(
    output_dir: Path, *, cfg: dict, measuring_ids: list[int], window_s: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Detection after a stimulation pulse in the Game phases, from the
    events of the measuring channels in [t0, t0 + window_s).

    The delay of an event is the time since the last pulse of its phase,
    also in samples, round(delay * sampling rate). The relative rate is the
    count per delay bin over the time the phase spent at that delay,
    relative to the same quantity at `reference_ms`, and the profile is its
    median over the Game phases. The recovery edge of a phase and the edge
    sample of the pooled delays follow the rules of design.yaml
    `posthoc.post_pulse_profile` (`events_per_sample`, `first_jump_sample`).
    The edge is an operational edge of the recorded count, with no
    physiological meaning (CODEBOOK.md, posthoc/).

    Returns the profile, the per-phase table and the values table.
    """
    fs_hz = float(cfg["sampling_rate_hz"])
    step = float(cfg["delay_bin_ms"])
    edges_ms = np.round(np.arange(0.0, float(cfg["delay_max_ms"]) + step / 2, step), 3)
    edges_s = edges_ms / 1000.0
    ref_lo, ref_hi = (float(x) for x in cfg["reference_ms"])
    reference = (edges_ms[:-1] >= ref_lo) & (edges_ms[1:] <= ref_hi)
    no_event_samples = float(cfg["no_event_ms"]) * fs_hz / 1000
    pooled_max = int(cfg["pooled_max_samples"])

    t0 = phase_starts(output_dir)
    game_t0 = t0[t0["phase"].isin(cfg["phases"])].sort_values(["measure_id", "phase"])
    events = pd.read_parquet(output_dir / "events.parquet", columns=[*_PHASE_KEYS, "timestamp_s", "channel"])
    events = events[events["channel"].isin(measuring_ids)].merge(game_t0, on=_PHASE_KEYS, how="inner")
    events = events[(events["timestamp_s"] >= events["t0"]) & (events["timestamp_s"] < events["t0"] + window_s)]
    stims = pd.read_parquet(output_dir / "stims.parquet", columns=["folder_utc", "phase", "timestamp_s"])
    pulses_by = {k: np.sort(g["timestamp_s"].to_numpy()) for k, g in stims.groupby(["folder_utc", "phase"])}
    events_by = {k: np.sort(g["timestamp_s"].to_numpy()) for k, g in events.groupby(["folder_utc", "phase"])}

    relative, rows, pooled = [], [], []
    for r in game_t0.itertuples(index=False):
        key = (r.folder_utc, r.phase)
        e, p = events_by.get(key, np.array([])), pulses_by.get(key, np.array([]))
        counts, exposure = pulse_delay_counts_and_exposure(e, p, r.t0, r.t0 + window_s, edges_s)
        rate = np.divide(counts, exposure, out=np.full_like(counts, np.nan), where=exposure > 0)
        relative.append(rate / (counts[reference].sum() / exposure[reference].sum()))
        d = pulse_delays_in_samples(e, p, fs_hz)
        pooled.append(d[d < pooled_max])
        before = events_per_sample(d, *cfg["edge_before_ms"], fs_hz)
        after = events_per_sample(d, *cfg["edge_after_ms"], fs_hz)
        rows.append(
            {
                "folder_utc": r.folder_utc,
                "measure_id": r.measure_id,
                "phase": r.phase,
                "events": len(e),
                "events_within_5ms": int(np.sum(d < no_event_samples)),
                "first_delay_samples": int(d.min()) if len(d) else None,
                "edge_ratio": after / before if before > 0 else np.nan,
            }
        )
    by_phase = pd.DataFrame(rows)
    by_phase["edge_present"] = by_phase["edge_ratio"] > float(cfg["edge_ratio"])

    profile = np.nanmedian(np.vstack(relative), axis=0)
    profile_table = pd.DataFrame(
        {"delay_ms_from": edges_ms[:-1], "delay_ms_to": edges_ms[1:], "relative_rate_median": profile}
    )

    hist = np.bincount(np.concatenate(pooled), minlength=pooled_max)
    edge_sample = first_jump_sample(
        hist, tuple(cfg["edge_search_samples"]), int(cfg["edge_lookback_samples"]), float(cfg["edge_jump"])
    )
    shortest = int(by_phase["first_delay_samples"].min())
    edge_before, edge_after = cfg["edge_before_ms"], cfg["edge_after_ms"]
    n = len(by_phase)
    values = [
        value_row(
            "game_events_in_window",
            int(by_phase["events"].sum()),
            n,
            "events.parquet",
            f"events of the measuring channels in [t0, t0 + {window_s:g}) s of the Game phases",
        ),
        value_row(
            "events_within_5ms_after_pulse",
            int(by_phase["events_within_5ms"].sum()),
            n,
            _PULSE_SOURCE,
            f"events on any measuring electrode less than {cfg['no_event_ms']:g} ms after the last pulse",
        ),
        value_row(
            "first_delay_samples_min",
            shortest,
            n,
            _PULSE_SOURCE,
            "shortest delay from the last pulse over the Game phases, in samples at 25 kHz",
        ),
        value_row(
            "first_delay_samples_max",
            int(by_phase["first_delay_samples"].max()),
            n,
            _PULSE_SOURCE,
            "longest of the per-phase shortest delays, in samples at 25 kHz",
        ),
        value_row(
            f"phases_first_delay_{shortest}_samples",
            int((by_phase["first_delay_samples"] == shortest).sum()),
            n,
            _PULSE_SOURCE,
            f"Game phases whose shortest delay is {shortest} samples ({shortest * 1000 / fs_hz:.2f} ms)",
        ),
        value_row(
            "recovery_edge_phases",
            int(by_phase["edge_present"].sum()),
            n,
            _PULSE_SOURCE,
            f"Game phases where events per sample in [{edge_after[0]}, {edge_after[1]}) ms exceed "
            f"{cfg['edge_ratio']} times those in [{edge_before[0]}, {edge_before[1]}) ms",
        ),
        value_row(
            "recovery_edge_ratio_median",
            float(by_phase["edge_ratio"].median()),
            n,
            _PULSE_SOURCE,
            "median over the Game phases of that ratio",
        ),
        value_row(
            "recovery_edge_sample",
            edge_sample if edge_sample is not None else float("nan"),
            n,
            _PULSE_SOURCE,
            f"first delay from {cfg['edge_search_samples'][0]} samples whose pooled count exceeds "
            f"{cfg['edge_jump']} times the mean of the {cfg['edge_lookback_samples']} samples before",
        ),
        value_row(
            "recovery_edge_ms",
            edge_sample * 1000.0 / fs_hz if edge_sample is not None else float("nan"),
            n,
            _PULSE_SOURCE,
            "recovery_edge_sample in ms",
        ),
    ]
    for k, (lo, hi) in enumerate(cfg["relative_rate_bands_ms"]):
        inside = (edges_ms[:-1] >= lo - 1e-9) & (edges_ms[1:] <= hi + 1e-9)
        definition = (
            f"mean of the median profile between {lo:g} and {hi:g} ms"
            + (f" (rate relative to {ref_lo:g}-{ref_hi:g} ms)" if k == 0 else "")
        )
        values.append(value_row(_band_name(lo, hi), float(np.mean(profile[inside])), n, _PULSE_SOURCE, definition))
    return profile_table, by_phase, values_frame(values)


# Serve angles


def rally_angles(ticks: pd.DataFrame, game: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """One row per MISS of a phase, with the hits of its rally, |vy| and the
    serve angle. Every event that is not a HIT is taken as a MISS, the only
    other kind in game_events.parquet.

    |vx| is constant and walls and paddle reflect the ball specularly, so
    |vy| keeps the value drawn at the serve and theta = arctan(|vy| / |vx|)
    holds for the whole rally. |vy| is the median of the non-zero
    |delta ball_y| between consecutive ticks in a window that opens at the
    later of after_previous_miss_s after the previous MISS (the first tick
    of the phase for the first rally, which no punishment or pause
    precedes) and (hits + 1) round trips plus window_margin_s before the
    MISS, and closes before_miss_s before the MISS. With min_ticks ticks or
    fewer in the window, or no change of ball_y, the angle is NaN.
    """
    ticks = ticks.sort_values("timestamp_s")
    ts, ball_y = ticks["timestamp_s"].to_numpy(), ticks["ball_y"].to_numpy()
    vx = float(cfg["vx_px_per_tick"])
    rows, hits, earliest = [], 0, ts[0]
    for event in game.sort_values("timestamp_s").itertuples(index=False):
        if event.kind == "HIT":
            hits += 1
            continue
        t_miss = event.timestamp_s
        opens = max(earliest, t_miss - (hits + 1) * cfg["round_trip_s"] - cfg["window_margin_s"])
        lo = np.searchsorted(ts, opens)
        hi = np.searchsorted(ts, t_miss - cfg["before_miss_s"])
        vy = np.nan
        if hi - lo > cfg["min_ticks"]:
            dy = np.abs(np.diff(ball_y[lo:hi]))
            dy = dy[dy > 0]
            if len(dy):
                vy = float(np.median(dy))
        theta = float(np.degrees(np.arctan(vy / vx)))
        rows.append(
            {
                "t_miss_s": t_miss,
                "hits": hits,
                "vy_px_per_tick": vy,
                "theta_deg": theta,
                "dtheta_deg": theta - cfg["theta_ref_deg"],
                "drift_px_per_return": cfg["round_trip_px"] * np.tan(np.radians(theta)) - cfg["return_height_px"],
            }
        )
        hits, earliest = 0, t_miss + cfg["after_previous_miss_s"]
    return rows


def longest_impact_run(game: pd.DataFrame, tol_px: float) -> tuple[int, float]:
    """Longest of the consecutive series of HITs within tol_px of the first
    impact of the series (MISSes in between ignored), and the time of that
    first HIT. A series may start at any HIT, as in s03 and s07: this is
    ball_impact_run of motor_control.csv."""
    hits = game[game["kind"] == "HIT"].sort_values("timestamp_s")
    y, t = hits["ball_y"].to_numpy(), hits["timestamp_s"].to_numpy()
    best, best_t = 0, np.nan
    for i in range(len(y)):
        j = i + 1
        while j < len(y) and abs(y[j] - y[i]) <= tol_px:
            j += 1
        if j - i > best:
            best, best_t = j - i, float(t[i])
    return best, best_t


def attach_rally_start(angles: pd.DataFrame, rallies: pd.DataFrame, t0: dict, tolerance_s: float) -> pd.DataFrame:
    """Add `t_start_rel_s` of rally_durations.csv to each MISS, from the rally
    whose end, t0 + t_start_rel_s + duration_s, is nearest to the MISS time
    within `tolerance_s`. A MISS with no such rally gets NaN, which
    `measure_serve_angles` reads as a rally out of the window."""
    rallies = rallies.copy()
    rallies["t_miss_s"] = [
        t0[(m, p)] + s + d
        for m, p, s, d in zip(
            rallies["measure_id"], rallies["phase"], rallies["t_start_rel_s"], rallies["duration_s"], strict=True
        )
    ]
    merged = pd.merge_asof(
        angles.sort_values("t_miss_s"),
        rallies[["measure_id", "phase", "t_miss_s", "t_start_rel_s"]].sort_values("t_miss_s"),
        on="t_miss_s",
        by=["measure_id", "phase"],
        direction="nearest",
        tolerance=tolerance_s,
    )
    return merged.sort_values(["measure_id", "phase", "rally_index"]).reset_index(drop=True)


def ace_reduction(rallies: pd.DataFrame, t1: tuple[float, float], t2: tuple[float, float], ace_max_hits: int) -> np.ndarray:
    """Per session: ace fraction in T1 minus ace fraction in T2 of G1,
    rallies assigned by their start."""
    out = []
    for _, g in rallies[rallies["phase"] == "G1"].groupby("measure_id"):
        in_t1 = g[(g["t_start_rel_s"] >= t1[0]) & (g["t_start_rel_s"] < t1[1])]
        in_t2 = g[(g["t_start_rel_s"] >= t2[0]) & (g["t_start_rel_s"] < t2[1])]
        out.append((in_t1["hits"] <= ace_max_hits).mean() - (in_t2["hits"] <= ace_max_hits).mean())
    return np.array(out)


def same_angle_pairs(long_rallies: pd.DataFrame, same_angle_deg: float) -> list[str]:
    """Long rallies in two phases of one session with the same serve angle."""
    pairs = []
    for session, g in long_rallies.groupby("measure_id"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.loc[i], g.loc[j]
                if a["phase"] != b["phase"] and abs(a["theta_deg"] - b["theta_deg"]) < same_angle_deg:
                    pairs.append(
                        f"{session} {a['phase']} and {b['phase']}: {a['hits']} and {b['hits']} hits "
                        f"at {a['theta_deg']:.3f} deg"
                    )
    return pairs


def measure_serve_angles(
    output_dir: Path, cfg: dict, tol_px: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-rally serve angles with their rally start, and the longest QC
    run of every phase."""
    game = pd.read_parquet(
        output_dir / "game_events.parquet", columns=["measure_id", "phase", "timestamp_s", "kind", "ball_y"]
    )
    rows, runs, t0 = [], [], {}
    for session in sorted(game["measure_id"].dropna().unique()):
        ticks = pq.read_table(
            output_dir / "ticks.parquet",
            columns=["measure_id", "phase", "timestamp_s", "ball_y"],
            filters=[("measure_id", "=", session)],
        ).to_pandas()
        for phase, tp in ticks.groupby("phase"):
            gp = game[(game["measure_id"] == session) & (game["phase"] == phase)]
            t0[(session, phase)] = float(tp["timestamp_s"].min())
            for k, r in enumerate(rally_angles(tp, gp, cfg)):
                rows.append({"measure_id": session, "phase": phase, "rally_index": k, **r})
            run, run_t = longest_impact_run(gp, tol_px)
            runs.append({"measure_id": session, "phase": phase, "ball_impact_run": run, "run_first_hit_s": run_t})

    angles = pd.DataFrame(rows)
    angles["is_first_serve"] = angles["rally_index"] == 0
    angles["in_band"] = angles["dtheta_deg"].abs() <= cfg["band_deg"]
    angles["session_number"] = session_number(angles["measure_id"])
    rallies = pd.read_csv(output_dir / "rally_durations.csv", float_precision="round_trip")
    angles = attach_rally_start(angles, rallies, t0, float(cfg["match_tolerance_s"]))
    angles["in_window"] = angles["t_start_rel_s"].notna()
    return angles[_BY_RALLY_COLUMNS], pd.DataFrame(runs)


def serve_values(angles: pd.DataFrame, cfg: dict, *, ace_max_hits: int, n_phases: int) -> list[dict[str, Any]]:
    """Summary over the rallies that started in the analysis window of the
    `n_phases` phases (the rows of rally_durations.csv). An ace is a rally of
    at most `ace_max_hits` hits (design.yaml `behaviour.ace_max_hits`), as in
    `ace_reduction`."""
    angles = angles[angles["in_window"]]
    band_deg, ref = cfg["band_deg"], cfg["theta_ref_deg"]
    measured = int(angles["theta_deg"].notna().sum())
    band = angles[angles["in_band"]]
    hits = int(angles["hits"].sum())
    src = _SERVE_SOURCE
    rows = [
        value_row(
            "rallies_total",
            len(angles),
            len(angles),
            src,
            f"rallies that started in the analysis window of the {n_phases} phases (rows of rally_durations.csv)",
        ),
        value_row("rallies_angle_measured", measured, len(angles), src, "rallies with a measured serve angle"),
        value_row("theta_min_deg", float(angles["theta_deg"].min()), measured, src, "smallest serve angle (deg)"),
        value_row("theta_max_deg", float(angles["theta_deg"].max()), measured, src, "largest serve angle (deg)"),
        value_row("serves_in_band", len(band), measured, src, f"serves within {band_deg} deg of {ref} deg"),
        value_row("serves_in_band_fraction", len(band) / measured, measured, src, "fraction of the measured serves"),
        value_row("hits_total", hits, len(angles), src, "hits of all rallies"),
        value_row("hits_from_band_serves", int(band["hits"].sum()), hits, src, "hits of the rallies served in the band"),
    ]
    for k in cfg["long_rally_hits"]:
        rows.append(
            value_row(
                f"rallies_{k}plus_total", int((angles["hits"] >= k).sum()), len(angles), src, f"rallies of {k} hits or more"
            )
        )
        rows.append(
            value_row(
                f"rallies_{k}plus_in_band",
                int((band["hits"] >= k).sum()),
                len(band),
                src,
                f"rallies of {k} hits or more served in the band",
            )
        )
    rows.append(
        value_row("aces_in_band", int((band["hits"] <= ace_max_hits).sum()), len(band), src, "serves in the band that ended in an ace")
    )
    first_n = int(cfg["first_sessions"])
    longest = int(cfg["long_rally_hits"][0])
    first = band[band["session_number"] <= first_n]
    for phase in _PHASES:
        q = first[first["phase"] == phase]
        prefix, scope = f"first{first_n}", f"sessions 1-{first_n}"
        rows += [
            value_row(f"{prefix}_band_serves_{phase}", len(q), len(q), src, f"{scope}, serves in the band, phase {phase}"),
            value_row(
                f"{prefix}_band_median_abs_dtheta_{phase}",
                float(q["dtheta_deg"].abs().median()),
                len(q),
                src,
                f"{scope}, median distance of those serves from {ref} deg, phase {phase}",
            ),
            value_row(
                f"{prefix}_band_hits_{phase}", int(q["hits"].sum()), len(q), src, f"{scope}, hits from those serves, phase {phase}"
            ),
            value_row(
                f"{prefix}_band_rallies_{longest}plus_{phase}",
                int((q["hits"] >= longest).sum()),
                len(q),
                src,
                f"{scope}, rallies of {longest} hits or more from those serves, phase {phase}",
            ),
            value_row(
                f"campaign_band_serves_{phase}",
                int((band["phase"] == phase).sum()),
                len(band),
                src,
                f"all sessions, serves in the band, phase {phase}",
            ),
        ]
    return rows


def whole_phase_values(angles: pd.DataFrame, cfg: dict, *, n_phases: int) -> list[dict[str, Any]]:
    """Counts over the whole `n_phases` phases, rallies started in the tail
    included."""
    tail = angles[~angles["in_window"]]
    src = _SERVE_SOURCE
    return [
        value_row(
            "whole_phase_rallies_total", len(angles), len(angles), src,
            f"rallies of the {n_phases} phases, tail included (MISS rows of game_events)",
        ),
        value_row(
            "whole_phase_rallies_angle_measured", int(angles["theta_deg"].notna().sum()), len(angles), src,
            "of these, rallies with a measured serve angle",
        ),
        value_row("whole_phase_hits_total", int(angles["hits"].sum()), len(angles), src, "hits of all these rallies"),
        value_row(
            "whole_phase_rallies_started_in_tail", len(tail), len(angles), src,
            "rallies that started after the analysis window (no row in rally_durations.csv)",
        ),
        value_row(
            "whole_phase_rallies_started_in_tail_in_band", int(tail["in_band"].sum()), len(tail), src,
            f"of these, serves within {cfg['band_deg']} deg of {cfg['theta_ref_deg']} deg",
        ),
    ]


def ace_values(angles: pd.DataFrame, *, t1: tuple[float, float], t2: tuple[float, float], ace_max_hits: int) -> list[dict[str, Any]]:
    """Ace reduction within G1, with and without the serves in the band: its
    Hodges-Lehmann estimate over the sessions and the number of sessions
    with a decrease. A session with no rally in T1 or in T2 of G1 has no
    ace reduction and is left out of the estimate, the count and `n`."""
    timed = angles[angles["t_start_rel_s"].notna()]
    source = f"{_SERVE_SOURCE};rally_durations.csv"
    rows = []
    for tag, what, rallies in (
        ("all", "all rallies", timed),
        ("without_band", "rallies served outside the band", timed[~timed["in_band"]]),
    ):
        d = ace_reduction(rallies, t1, t2, ace_max_hits)
        n = int(np.isfinite(d).sum())
        rows += [
            value_row(
                f"ace_reduction_G1_{tag}_HL",
                hodges_lehmann_point(d),
                n,
                source,
                f"ace fraction in T1 minus T2 within G1, {what}, Hodges-Lehmann estimate (descriptive)",
            ),
            value_row(
                f"ace_reduction_G1_{tag}_n_decrease",
                int(np.sum(d > 0)),
                n,
                source,
                "sessions whose ace fraction is lower in T2 than in T1",
            ),
        ]
    return rows


def qc_values(angles: pd.DataFrame, runs: pd.DataFrame, motor: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """The recomputed QC run against motor_control.csv, and the serve angle
    of the rally in which the run starts for the phases named in cfg."""
    runs = runs.merge(motor, on=["measure_id", "phase"], suffixes=("", "_package"))
    equal = int((runs["ball_impact_run"] == runs["ball_impact_run_package"]).sum())
    rows = [
        value_row(
            "qc_runs_equal_to_package",
            equal,
            len(runs),
            "game_events.parquet;diagnostics/motor_control.csv",
            "phases whose recomputed run equals ball_impact_run",
        ),
    ]
    for session, phase in cfg["qc_phases"]:
        run = runs[(runs["measure_id"] == session) & (runs["phase"] == phase)].iloc[0]
        in_phase = angles[(angles["measure_id"] == session) & (angles["phase"] == phase)]
        serve = in_phase[in_phase["t_miss_s"] >= run["run_first_hit_s"]].iloc[0]
        rows += [
            value_row(
                f"qc_run_{session}_{phase}", int(run["ball_impact_run"]), 1, "game_events.parquet",
                "longest QC run of the phase",
            ),
            value_row(
                f"qc_run_{session}_{phase}_serve_theta_deg", float(serve["theta_deg"]), 1, _SERVE_SOURCE,
                "serve angle of the rally in which the run starts",
            ),
            value_row(
                f"qc_run_{session}_{phase}_serve_abs_dtheta_deg", float(abs(serve["dtheta_deg"])), 1, _SERVE_SOURCE,
                f"distance of that serve from {cfg['theta_ref_deg']} deg",
            ),
        ]
    return rows


def repeat_values(angles: pd.DataFrame, long_rallies: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """Serves repeated across the phases of a session."""
    same = float(cfg["same_angle_deg"])
    longest = int(cfg["long_rally_hits"][0])
    firsts = angles[angles["is_first_serve"]].pivot(index="measure_id", columns="phase", values="theta_deg")
    g1_rest = (firsts["G1"] - firsts["REST"]).abs() < same
    g1_g2 = (firsts["G1"] - firsts["G2"]).abs() < same
    pairs = same_angle_pairs(long_rallies, same)
    return [
        value_row(
            "first_serve_same_in_three_phases",
            int((g1_rest & g1_g2).sum()),
            len(firsts),
            _SERVE_SOURCE,
            f"sessions whose first serve has the same angle in G1, Rest and G2 (within {same:g} deg)",
        ),
        value_row(
            "first_serve_not_measured",
            int(firsts.isna().any(axis=1).sum()),
            len(firsts),
            _SERVE_SOURCE,
            "sessions whose first serve could not be measured in at least one phase",
        ),
        value_row(
            f"rallies_{longest}plus_same_angle_pairs",
            len(pairs),
            len(long_rallies),
            _SERVE_SOURCE,
            f"pairs of rallies of {longest} hits or more in two phases of one session with the same serve angle: "
            + "; ".join(pairs),
        ),
    ]


def serve_angles(output_dir: Path, *, design: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Serve angle of every rally, the rallies of at least the first value
    of design.yaml `posthoc.serve_angles.long_rally_hits` hits that started
    in the analysis window, and the summary values. Returns (by_rally,
    long_rallies, values)."""
    cfg = design["posthoc"]["serve_angles"]
    tol_px = float(design["qc"]["ball_qc"]["tol_px"])
    windows = design["windows"]
    t1 = tuple(float(x) for x in windows["t1"])
    t2 = tuple(float(x) for x in windows["t2"])
    motor = pd.read_csv(
        output_dir / "diagnostics" / "motor_control.csv",
        usecols=["measure_id", "phase", "ball_impact_run"],
        float_precision="round_trip",
    )

    angles, runs = measure_serve_angles(output_dir, cfg, tol_px)
    longest = int(cfg["long_rally_hits"][0])
    long_rallies = angles[angles["in_window"] & (angles["hits"] >= longest)][["measure_id", "phase", "hits", "theta_deg"]]
    ace_max_hits = int(design["behaviour"]["ace_max_hits"])
    values = [
        *serve_values(angles, cfg, ace_max_hits=ace_max_hits, n_phases=len(motor)),
        *whole_phase_values(angles, cfg, n_phases=len(motor)),
        *ace_values(angles, t1=t1, t2=t2, ace_max_hits=ace_max_hits),
        *qc_values(angles, runs, motor, cfg),
        *repeat_values(angles, long_rallies, cfg),
    ]
    return angles, long_rallies, values_frame(values)


# Entry point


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


def run(output_dir: Path, design: dict) -> dict[str, pd.DataFrame]:
    """Compute both families of values and return the tables by file name."""
    if design["posthoc"]["role"] != "descriptive_only":
        raise ValueError(f"design.yaml posthoc.role must be descriptive_only, not {design['posthoc']['role']!r}.")
    measuring_ids = list(design["neural"]["channels"]["measuring_ids"])
    window_s = float(design["windows"]["analysis_window_s"])
    profile, pulse_by_phase, pulse_values = post_pulse_profile(
        output_dir, cfg=design["posthoc"]["post_pulse_profile"], measuring_ids=measuring_ids, window_s=window_s
    )
    by_rally, long_rallies, serve_table = serve_angles(output_dir, design=design)
    return {
        "post_pulse_profile.csv": profile,
        "post_pulse_by_phase.csv": pulse_by_phase,
        "post_pulse_values.csv": pulse_values,
        "serve_angles_by_rally.csv": by_rally,
        "serve_angles_rallies_30plus.csv": long_rallies,
        "serve_angles_values.csv": serve_table,
    }


def main() -> None:
    """Run as `python cl1/s09_posthoc.py` after s01-s08. Writes only
    output/posthoc/."""
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)

    tables = run(_DEFAULT_OUTPUT_DIR, design)
    out_dir = _DEFAULT_OUTPUT_DIR / _POSTHOC_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        write_csv(table, out_dir / name)
    print(f"s09_posthoc: wrote {len(tables)} table(s) to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
