"""s08_discussion_descriptives - descriptive values of the campaign.

Reads long.csv, events.parquet, game_events.parquet, ticks.parquet and the
diagnostics tables behaviour_window_differences.csv, motor_control.csv,
electrode_role_summary.csv and electrode_role_rates.csv, and writes
diagnostics/discussion_descriptives.csv and
diagnostics/two_electrode_event_share.csv (columns in CODEBOOK.md).
`main()` also reads design.yaml, and manifest.parquet for its checks. The
sessions, channels and bounds of the values are in design.yaml
`discussion`, with the sessions numbered by campaign order from 1. The
values are descriptive, such as counts, medians and Hodges-Lehmann point
estimates, with no test and no confidence interval.
"""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
_DEFAULT_DIAGNOSTICS_DIR = _DEFAULT_OUTPUT_DIR / "diagnostics"
_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"

_BEHAVIOUR_METRICS = ("ace_ratio", "hit_miss", "longest_rally")
_PHASES = ("G1", "REST", "G2")

_ROW_COLUMNS = ["name", "value", "n", "source_file", "definition"]

_LONG_G2_RALLY_COLUMNS = ("immobile_fraction", "immobile_max_run_s", "endstop_fraction", "ball_impact_run")
_SENSORY_ROLE = "sensory"
_MOTOR_ROLES = ("motor_up", "motor_down")
_SAMPLING_RATE_HZ = 25_000.0  # event timestamps lie on the 40-us sample grid
_PHASE_KEYS = ["folder_utc", "measure_id", "phase"]


def _walsh_averages(d: np.ndarray) -> np.ndarray:
    """The n(n + 1)/2 Walsh averages (d_i + d_j)/2 with i <= j, sorted.
    s05, s08 and s09 each have their own copy."""
    n = len(d)
    i, j = np.triu_indices(n)
    return np.sort((d[i] + d[j]) / 2.0)


def _hodges_lehmann_point(d: np.ndarray) -> float:
    """The Hodges-Lehmann pseudomedian: the median of the n(n+1)/2 Walsh
    averages (d_i+d_j)/2, i<=j, not the median of the differences."""
    return float(np.median(_walsh_averages(d)))


def campaign_order(identity_df: pd.DataFrame) -> pd.DataFrame:
    """One row per session with its `campaign_order` (1 to n), by the order
    of `folder_utc`, a UTC timestamp, so neither a session list nor
    manifest.parquet is needed."""
    sessions = (
        identity_df[["measure_id", "folder_utc"]]
        .drop_duplicates()
        .sort_values("folder_utc")
        .reset_index(drop=True)
    )
    sessions["campaign_order"] = sessions.index + 1
    return sessions[["measure_id", "campaign_order"]]


def _sign_count_rows(window_diffs: pd.DataFrame) -> list[dict[str, Any]]:
    """Per metric and phase, the number of primary-set sessions whose
    `delta_polarity` (T2 - T1 with polarity) is positive, negative or zero."""
    rows: list[dict[str, Any]] = []
    source = "diagnostics/behaviour_window_differences.csv"
    for metric in _BEHAVIOUR_METRICS:
        for phase in _PHASES:
            sub = window_diffs[(window_diffs["metric"] == metric) & (window_diffs["phase"] == phase)]
            delta = sub["delta_polarity"].dropna()
            counts = {
                "positive": int((delta > 0).sum()),
                "negative": int((delta < 0).sum()),
                "zero": int((delta == 0).sum()),
            }
            for sign_name, count in counts.items():
                rows.append({
                    "name": f"sign_count_{metric}_{phase}_{sign_name}",
                    "value": count,
                    "n": int(len(delta)),
                    "source_file": source,
                    "definition": (
                        f"Number of primary-set sessions with delta_polarity {sign_name} "
                        f"for metric={metric!r}, phase={phase!r}."
                    ),
                })
    return rows


def _phase_value_series(window_diffs: pd.DataFrame, metric: str, phase: str, which: str) -> pd.Series:
    sub = window_diffs[(window_diffs["metric"] == metric) & (window_diffs["phase"] == phase)]
    return sub.set_index("measure_id")[which]


def _paired_hl_rows(
    window_diffs: pd.DataFrame,
    *,
    metric: str,
    phase_a: str, which_a: str,
    phase_b: str, which_b: str,
    label: str,
) -> list[dict[str, Any]]:
    """Hodges-Lehmann pseudomedian of `phase_b.which_b - phase_a.which_a`
    paired by `measure_id`, NaN with no pair, and the numbers of positive
    and negative differences. A session missing either value is left out,
    and a zero difference counts in the estimate and in `n`, not in a sign."""
    a = _phase_value_series(window_diffs, metric, phase_a, which_a)
    b = _phase_value_series(window_diffs, metric, phase_b, which_b)
    common = a.index.intersection(b.index)
    d = (b.loc[common] - a.loc[common]).dropna()
    d_arr = d.to_numpy(dtype=float)

    source = "diagnostics/behaviour_window_differences.csv"
    contrast_desc = f"({phase_b} {which_b} - {phase_a} {which_a}) for metric={metric!r}, paired by session"
    hl = _hodges_lehmann_point(d_arr) if len(d_arr) else float("nan")
    return [
        {
            "name": f"hl_{label}", "value": hl, "n": int(len(d_arr)), "source_file": source,
            "definition": f"Hodges-Lehmann pseudomedian of {contrast_desc}.",
        },
        {
            "name": f"hl_{label}_n_positive", "value": int((d_arr > 0).sum()), "n": int(len(d_arr)),
            "source_file": source, "definition": f"Number of sessions with a positive {contrast_desc}.",
        },
        {
            "name": f"hl_{label}_n_negative", "value": int((d_arr < 0).sum()), "n": int(len(d_arr)),
            "source_file": source, "definition": f"Number of sessions with a negative {contrast_desc}.",
        },
    ]


def _full_window_median_rows(long_df: pd.DataFrame, window_s: float) -> list[dict[str, Any]]:
    """Median of each behavioural metric, per phase, on the full window
    [0, window_s), across the sessions of long.csv."""
    rows: list[dict[str, Any]] = []
    full = long_df[long_df["window"] == "full"]
    for metric in _BEHAVIOUR_METRICS:
        for phase in _PHASES:
            sub = full[(full["metric"] == metric) & (full["phase"] == phase)]
            values = sub["value"].dropna()
            rows.append({
                "name": f"median_full_{metric}_{phase}",
                "value": float(values.median()) if len(values) else float("nan"),
                "n": int(len(values)),
                "source_file": "long.csv",
                "definition": (
                    f"Median of metric={metric!r} on window='full' ([0,{window_s:g}) s), "
                    f"phase={phase!r}, across the sessions of long.csv."
                ),
            })
    return rows


def _motor_share_rows(electrode_role_summary: pd.DataFrame, order: pd.DataFrame) -> list[dict[str, Any]]:
    """The mean `motor_share` of each session over its phases, one row per
    session. A session missing from `order` raises KeyError."""
    order_by_measure_id = order.set_index("measure_id")["campaign_order"]
    per_session = electrode_role_summary.groupby("measure_id")["motor_share"]
    rows: list[dict[str, Any]] = []
    for measure_id, group in per_session:
        values = group.dropna()
        rows.append({
            "name": f"motor_share_{measure_id}",
            "value": float(values.mean()) if len(values) else float("nan"),
            "n": int(len(values)),
            "source_file": "diagnostics/electrode_role_summary.csv",
            "definition": (
                "Mean of motor_share (motor_up+motor_down share of that phase's total "
                f"array events) across G1/REST/G2 for session {measure_id} "
                f"(campaign order {int(order_by_measure_id[measure_id])})."
            ),
        })
    return rows


def _motor_control_group_rows(motor_control: pd.DataFrame, order: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """Summaries of `|MBI_command|`, `immobile_max_run_s` and
    `endstop_fraction` over the three session groups of design.yaml
    `discussion.motor_sessions`: the first sessions, the last ones (counted
    back from the number of sessions) and a middle range."""
    groups = cfg["motor_sessions"]
    n_first, n_last = int(groups["first"]), int(groups["last"])
    mid_lo, mid_hi = (int(s) for s in groups["middle"])
    mc = motor_control.merge(order, on="measure_id", how="inner")
    # build_discussion_descriptives builds `order` from motor_control itself,
    # so this guards a direct call with another order.
    missing = set(motor_control["measure_id"]) - set(order["measure_id"])
    if missing:
        raise ValueError(
            f"s08_discussion_descriptives: motor_control.csv has session(s) {sorted(missing)} "
            "with no campaign_order in the order passed in - "
            "cannot group by campaign order without silently dropping them."
        )
    n_total = int(order["campaign_order"].max())
    # The summaries run over the three phases of each session: a missing or
    # repeated phase stops the run instead of changing what a group holds.
    bad = sorted(m for m, phases in mc.groupby("measure_id")["phase"] if sorted(phases) != sorted(_PHASES))
    if bad:
        raise ValueError(f"s08_discussion_descriptives: motor_control.csv lacks or repeats a phase for {bad}.")

    first = mc[mc["campaign_order"] <= n_first]
    last = mc[mc["campaign_order"] > n_total - n_last]
    middle = mc[(mc["campaign_order"] >= mid_lo) & (mc["campaign_order"] <= mid_hi)]
    first_tag, last_tag, mid_tag = f"first{n_first}", f"last{n_last}", f"{mid_lo}_{mid_hi}"
    first_sessions, last_sessions = f"1-{n_first}", f"{n_total - n_last + 1}-{n_total}"
    mid_sessions = f"{mid_lo}-{mid_hi}"

    source = "diagnostics/motor_control.csv"
    rows: list[dict[str, Any]] = []

    abs_mbi_first = first["MBI_command"].abs().dropna()
    abs_mbi_last = last["MBI_command"].abs().dropna()
    abs_mbi_middle = middle["MBI_command"].abs().dropna()
    rows.append({
        "name": f"median_abs_mbi_command_{first_tag}", "value": float(abs_mbi_first.median()) if len(abs_mbi_first) else float("nan"),
        "n": int(len(abs_mbi_first)), "source_file": source,
        "definition": f"Median of |MBI_command| over the phases (G1/REST/G2) of campaign sessions {first_sessions}.",
    })
    rows.append({
        "name": f"median_abs_mbi_command_{last_tag}", "value": float(abs_mbi_last.median()) if len(abs_mbi_last) else float("nan"),
        "n": int(len(abs_mbi_last)), "source_file": source,
        "definition": f"Median of |MBI_command| over the phases (G1/REST/G2) of campaign sessions {last_sessions}.",
    })
    rows.append({
        "name": f"min_abs_mbi_command_{mid_tag}", "value": float(abs_mbi_middle.min()) if len(abs_mbi_middle) else float("nan"),
        "n": int(len(abs_mbi_middle)), "source_file": source,
        "definition": f"Minimum of |MBI_command| over the phases (G1/REST/G2) of campaign sessions {mid_sessions}.",
    })

    # "All three phases exceed" needs the value of every phase: an NA stops
    # the run instead of being dropped from the minimum.
    if mc["immobile_max_run_s"].isna().any():
        raise ValueError("s08_discussion_descriptives: motor_control.csv has an NA immobile_max_run_s.")
    dwell_first = first["immobile_max_run_s"]
    dwell_last = last["immobile_max_run_s"]
    max_first = float(dwell_first.max())
    rows.append({
        "name": f"max_immobile_max_run_s_{first_tag}", "value": max_first,
        "n": int(len(dwell_first)), "source_file": source,
        "definition": f"Maximum of immobile_max_run_s over the phases (G1/REST/G2) of campaign sessions {first_sessions}.",
    })
    last_min_over_phases = last.groupby("measure_id")["immobile_max_run_s"].min()
    n_sessions_all_exceed = int((last_min_over_phases > max_first).sum())
    rows.append({
        "name": f"n_sessions_{last_tag}_all_phases_exceed_{first_tag}_max", "value": n_sessions_all_exceed,
        "n": int(len(last_min_over_phases)), "source_file": source,
        "definition": (
            f"Number of the last {n_last} campaign sessions where all three phases' "
            f"immobile_max_run_s exceed max_immobile_max_run_s_{first_tag}."
        ),
    })
    rows.append({
        "name": f"max_immobile_max_run_s_{last_tag}", "value": float(dwell_last.max()),
        "n": int(len(dwell_last)), "source_file": source,
        "definition": f"Maximum of immobile_max_run_s over the phases (G1/REST/G2) of campaign sessions {last_sessions}.",
    })

    endstop_middle = middle["endstop_fraction"].dropna()
    rows.append({
        "name": f"min_endstop_fraction_{mid_tag}", "value": float(endstop_middle.min()) if len(endstop_middle) else float("nan"),
        "n": int(len(endstop_middle)), "source_file": source,
        "definition": f"Minimum of endstop_fraction over the phases (G1/REST/G2) of campaign sessions {mid_sessions}.",
    })
    rows.append({
        "name": f"max_endstop_fraction_{mid_tag}", "value": float(endstop_middle.max()) if len(endstop_middle) else float("nan"),
        "n": int(len(endstop_middle)), "source_file": source,
        "definition": f"Maximum of endstop_fraction over the phases (G1/REST/G2) of campaign sessions {mid_sessions}.",
    })
    return rows


def _row(name: str, value: Any, n: int, source: str, definition: str) -> dict[str, Any]:
    """One row of discussion_descriptives.csv. Pass a count as an int and a
    measured quantity as a float: the type is kept in the CSV."""
    return {"name": name, "value": value, "n": int(n), "source_file": source, "definition": definition}


def _plain(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("a values table holds numbers or text, not booleans")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def values_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The rows as a table whose value column keeps each row's own type, so a
    count is written as an integer and a measured quantity as a decimal."""
    names = [r["name"] for r in rows]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"s08_discussion_descriptives: duplicate row names {duplicates}")
    frame = pd.DataFrame(rows, columns=_ROW_COLUMNS)
    frame["value"] = pd.Series([_plain(r["value"]) for r in rows], dtype=object)
    return frame


def _session_number(order: pd.DataFrame) -> pd.Series:
    """Campaign order indexed by measure_id."""
    return order.set_index("measure_id")["campaign_order"]


def fano_median_rows(full: pd.DataFrame) -> list[dict[str, Any]]:
    """Median over sessions of the 1-s Fano factor, per phase (long.csv, window full)."""
    rows = []
    for phase in _PHASES:
        v = full.loc[(full["metric"] == "fano") & (full["phase"] == phase), "value"].dropna()
        rows.append(
            _row(
                f"median_full_fano_1s_{phase}", float(v.median()), len(v), "long.csv",
                f"median over sessions of the 1-s Fano factor, phase {phase}",
            )
        )
    return rows


def mobile_fraction_rows(motor_control: pd.DataFrame) -> list[dict[str, Any]]:
    """Median over the phases of 1 - immobile_fraction."""
    return [
        _row(
            "median_mobile_fraction_all_phases",
            float((1 - motor_control["immobile_fraction"]).median()),
            len(motor_control),
            "diagnostics/motor_control.csv",
            f"median over the {len(motor_control)} phases of 1 - immobile_fraction",
        )
    ]


def longest_rally_by_phase(full: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    """Longest rally per session and phase, with the Page contribution
    L_s - 12 = rank(G2) - rank(Rest), midranks within the session."""
    lr = full[full["metric"] == "longest_rally"].pivot(index="measure_id", columns="phase", values="value").sort_index()
    ranks = lr[["REST", "G1", "G2"]].rank(axis=1, method="average")
    lr["page_contribution"] = ranks["G2"] - ranks["REST"]
    lr["session"] = _session_number(order).reindex(lr.index)
    if lr["session"].isna().any():
        raise ValueError("s08_discussion_descriptives: long.csv session without a campaign order")
    return lr


def page_rows(lr: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """Page contributions for longest rally by session group, L, and the
    ordering Rest <= G1 <= G2."""
    rows = []
    s = lr["session"]
    for tag, (lo, hi) in cfg["page_groups"].items():
        sel = (s >= lo) & (s <= hi)
        rows.append(
            _row(
                f"page_longest_rally_contribution_{tag}", float(lr.loc[sel, "page_contribution"].sum()), int(sel.sum()),
                "long.csv", f"sum over sessions {lo}-{hi} of L_s - 12 = rank(G2) - rank(Rest), midranks within session",
            )
        )
    rows.append(
        _row(
            "page_longest_rally_L", float(12 * len(lr) + lr["page_contribution"].sum()), len(lr), "long.csv",
            "L = 12 n + sum of the contributions",
        )
    )
    held = (lr["REST"] <= lr["G1"]) & (lr["G1"] <= lr["G2"])
    n_first = int(cfg["ordering_first_sessions"])
    first = s <= n_first
    rows += [
        _row(
            "ordering_rest_le_g1_le_g2_sessions", int(held.sum()), len(lr), "long.csv",
            "sessions with Rest <= G1 <= G2 for longest rally",
        ),
        _row(
            f"ordering_rest_le_g1_le_g2_among_first{n_first}", int(held[first].sum()), int(first.sum()),
            "long.csv", f"of these, sessions among the first {n_first}",
        ),
    ]
    return rows


def long_g2_rally_rows(motor_control: pd.DataFrame, order: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """Whole-phase motor values of the G2 phases with the long rallies named
    in the text (values of the whole G2 phase, not of the single rally)."""
    g2 = motor_control[motor_control["phase"] == "G2"].merge(order, on="measure_id").set_index("campaign_order")
    rows = []
    for tag, sessions in cfg["long_g2_rally_sessions"].items():
        q = g2.loc[list(sessions)]
        for column in _LONG_G2_RALLY_COLUMNS:
            for which in ("min", "max"):
                value = q[column].min() if which == "min" else q[column].max()
                value = int(value) if column == "ball_impact_run" else float(value)
                rows.append(
                    _row(
                        f"g2_long_rally_{tag}_{column}_{which}", value, len(q), "diagnostics/motor_control.csv",
                        f"whole G2 phase, {'minimum' if which == 'min' else 'maximum'} of {column}",
                    )
                )
    return rows


def _measuring(roles: pd.DataFrame, measuring_ids: list[int]) -> pd.DataFrame:
    measuring = roles[roles["channel"].isin(measuring_ids)]
    n_channels = measuring.groupby(_PHASE_KEYS)["channel"].nunique()
    if (n_channels != len(measuring_ids)).any():
        raise ValueError("s08_discussion_descriptives: electrode_role_rates.csv lacks measuring channels in some phase")
    return measuring


def rest_share_rows(roles: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """Per session, share of the Rest events carried by each named pair of
    channels (electrode_role_rates.csv, analysis window)."""
    rest = roles[roles["phase"] == "REST"]
    rows = []
    for a, b in cfg["rest_share_pairs"]:
        share = rest[rest["channel"].isin((a, b))].groupby("measure_id")["share_of_phase_total"].sum().sort_index()
        rows += [
            _row(
                f"rest_share_ch{a}_{b}_{mid}", float(v), 1, "diagnostics/electrode_role_rates.csv",
                f"share of the Rest events carried by channels {a} and {b}",
            )
            for mid, v in share.items()
        ]
    return rows


def two_electrode_event_share(roles: pd.DataFrame, measuring_ids: list[int]) -> pd.DataFrame:
    """Per phase: the two most active measuring electrodes (most events in
    the analysis window, ties broken by the lower channel number) and the
    share of the phase's events they carry."""
    measuring = _measuring(roles, measuring_ids)
    rows = []
    for key, g in measuring.groupby(_PHASE_KEYS, sort=True):
        top = g.sort_values(["n_events", "channel"], ascending=[False, True]).head(2)
        rows.append(
            {
                **dict(zip(_PHASE_KEYS, key, strict=True)),
                "electrodes": ";".join(str(int(c)) for c in top["channel"]),
                "n_events": int(g["n_events"].sum()),
                "event_share": float(top["n_events"].sum() / g["n_events"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["measure_id", "phase"]).reset_index(drop=True)


def two_electrode_rows(table: pd.DataFrame, roles: pd.DataFrame, order: pd.DataFrame, cfg: dict) -> list[dict[str, Any]]:
    """Summary of the event share of the two most active electrodes, the
    most frequent pair by session group, and the share of the two channels
    of `late_pair` in the last session group."""
    src = "diagnostics/electrode_role_rates.csv"
    share = table["event_share"]
    rows = [
        _row(
            "two_electrode_event_share_median_all", float(share.median()), len(table), src,
            f"median over the {len(table)} phases of the share of the events carried by the two most active electrodes",
        ),
        _row("two_electrode_event_share_min", float(share.min()), len(table), src, "smallest of these shares"),
        _row("two_electrode_event_share_max", float(share.max()), len(table), src, "largest of these shares"),
    ]
    session = table["measure_id"].map(_session_number(order))
    pair = table["electrodes"].map(lambda e: "+".join(str(c) for c in sorted(int(x) for x in e.split(";"))))
    for tag, (lo, hi) in cfg["pair_groups"].items():
        sel = pair[(session >= lo) & (session <= hi)]
        counts = sel.value_counts()
        top = sorted(counts.index, key=lambda p: (-counts[p], p))[0]
        rows += [
            _row(
                f"two_electrode_top_pair_{tag}", top, len(sel), src,
                f"most frequent pair of most active electrodes over the phases of sessions {lo}-{hi}",
            ),
            _row(
                f"two_electrode_top_pair_{tag}_phases", int(counts[top]), len(sel), src,
                f"phases of sessions {lo}-{hi} whose two most active electrodes are that pair",
            ),
        ]
    tag, (lo, hi) = list(cfg["pair_groups"].items())[-1]
    a, b = cfg["late_pair"]
    late = roles[roles["measure_id"].map(_session_number(order)).between(lo, hi)]
    pair_share = late[late["channel"].isin((a, b))].groupby(["measure_id", "phase"])["share_of_phase_total"].sum()
    rest_share = pair_share[pair_share.index.get_level_values("phase") == "REST"]
    rows += [
        _row(
            f"share_ch{a}_{b}_median_{tag}", float(pair_share.median()), len(pair_share), src,
            f"median over the phases of sessions {lo}-{hi} of the share of the events carried by channels {a} and {b}",
        ),
        _row(
            f"share_ch{a}_{b}_median_{tag}_REST", float(rest_share.median()), len(rest_share), src,
            f"the same over the Rest phases of sessions {lo}-{hi}",
        ),
    ]
    return rows


def feedback_rate_rows(
    roles: pd.DataFrame, order: pd.DataFrame, cfg: dict, *, feedback_ids: list[int], measuring_ids: list[int]
) -> list[dict[str, Any]]:
    """Event rates of the feedback set (design.yaml neural.channels.feedback_ids):
    mean rate_hz of the named channels over the phases of the first and the
    last sessions, and the largest mean among the other feedback electrodes.
    Stops if the feedback set leaves out a sensory electrode or holds a
    motor one, as recorded in electrode_role_rates.csv."""
    if not set(feedback_ids) <= set(measuring_ids):
        raise ValueError("design.yaml neural.channels.feedback_ids must be measuring electrodes")
    sensory = set(roles.loc[roles["role"] == _SENSORY_ROLE, "channel"])
    motor = set(roles.loc[roles["role"].isin(_MOTOR_ROLES), "channel"])
    if not sensory <= set(feedback_ids) or motor & set(feedback_ids):
        raise ValueError(
            "design.yaml neural.channels.feedback_ids must hold every sensory electrode and no motor one "
            f"(sensory {sorted(sensory)}, motor {sorted(motor)})"
        )
    src = "diagnostics/electrode_role_rates.csv"
    session = roles["measure_id"].map(_session_number(order))
    named = list(cfg["feedback_named_channels"])
    others = [c for c in feedback_ids if c not in named]
    rows = []
    for tag, (lo, hi) in cfg["feedback_periods"].items():
        period = roles[session.between(lo, hi)]
        n_phases = period[_PHASE_KEYS].drop_duplicates().shape[0]
        mean_rate = period[period["channel"].isin(feedback_ids)].groupby("channel")["rate_hz"].mean()
        for channel in named:
            rows.append(
                _row(
                    f"feedback_rate_hz_ch{channel}_{tag}", float(mean_rate[channel]), n_phases, src,
                    f"mean of rate_hz of channel {channel} over the phases of sessions {lo}-{hi}",
                )
            )
        best = mean_rate[others].sort_values(ascending=False, kind="stable")
        rows += [
            _row(
                f"feedback_others_max_rate_hz_{tag}", float(best.iloc[0]), n_phases, src,
                f"largest mean rate_hz over the phases of sessions {lo}-{hi} among the other {len(others)} "
                "electrodes of the feedback set",
            ),
            _row(
                f"feedback_others_max_rate_channel_{tag}", int(best.index[0]), n_phases, src,
                "channel with that largest mean rate",
            ),
        ]
    return rows


def phase_spans(output_dir: Path) -> pd.DataFrame:
    """First and last tick of every phase, reading ticks.parquet one row
    group at a time."""
    pf = pq.ParquetFile(output_dir / "ticks.parquet")
    columns = [*_PHASE_KEYS, "timestamp_s"]
    parts = [
        pf.read_row_group(i, columns=columns).to_pandas().groupby(_PHASE_KEYS, as_index=False)["timestamp_s"]
        .agg(t_first="min", t_last="max")
        for i in range(pf.num_row_groups)
    ]
    return pd.concat(parts).groupby(_PHASE_KEYS, as_index=False).agg(t_first=("t_first", "min"), t_last=("t_last", "max"))


def exact_end_rows(spans: pd.DataFrame, window_s: float, cfg: dict) -> list[dict[str, Any]]:
    """Phases whose recorded duration (last tick minus first tick) is the
    analysis window, and the shortest recorded duration."""
    tolerance_s = float(cfg["exact_end_tolerance_s"])
    spans = spans.assign(span_s=spans["t_last"] - spans["t_first"])
    exact = spans[(spans["span_s"] - window_s).abs() < tolerance_s].sort_values(["measure_id", "phase"])
    return [
        _row(
            f"phases_ending_exactly_{window_s:g}s", len(exact), len(spans), "ticks.parquet",
            f"phases whose last tick is within {tolerance_s} s of {window_s:g} s after the first: "
            + ";".join(exact["measure_id"] + " " + exact["phase"]),
        ),
        _row(
            "phase_span_min_s", float(spans["span_s"].min()), len(spans), "ticks.parquet",
            "shortest phase, last tick minus first tick (s)",
        ),
    ]


def seconds_since_last_miss(times: np.ndarray, misses: np.ndarray) -> np.ndarray:
    """Time since the last MISS at or before each time; inf before the first."""
    if len(misses) == 0:
        return np.full(len(times), np.inf)
    j = np.searchsorted(misses, times, side="right") - 1
    return np.where(j >= 0, times - misses[np.clip(j, 0, None)], np.inf)


def inter_event_intervals(events: pd.DataFrame) -> pd.DataFrame:
    """Per-channel intervals between consecutive events of a phase, in
    samples, round(delta_t * 25000): each row is the second event."""
    events = events.sort_values(["folder_utc", "phase", "channel", "timestamp_s"])
    iei_s = events.groupby(["folder_utc", "phase", "channel"])["timestamp_s"].diff()
    out = events.assign(iei_s=iei_s).dropna(subset=["iei_s"])
    return out.assign(iei_samples=np.round(out["iei_s"].to_numpy() * _SAMPLING_RATE_HZ).astype(int))


def _interval_set_rows(
    selected: pd.DataFrame,
    game: pd.DataFrame,
    all_ieis: int,
    game_phases: pd.MultiIndex,
    misses: dict,
    *,
    tag: str,
    what: str,
    scope: str,
    suffix: str,
    with_all_share: bool,
    channel: int,
    after_miss_s: float,
) -> list[dict[str, Any]]:
    """Count, shares and per-phase range of a set of Game-phase intervals,
    every Game phase included."""
    per_phase = selected.groupby(["folder_utc", "phase"]).size().reindex(game_phases, fill_value=0)
    within = 0
    for key, g in selected.groupby(["folder_utc", "phase"]):
        since = seconds_since_last_miss(g["timestamp_s"].to_numpy(), misses.get(key, np.array([])))
        within += int(((since >= 0) & (since < after_miss_s)).sum())
    n = len(selected)
    src = "events.parquet"
    rows = [
        _row(f"game_{tag}_n{suffix}", n, len(game), src, f"per-channel IEIs {what} in the Game phases, {scope}"),
        _row(f"game_{tag}_fraction_of_game_ieis{suffix}", n / len(game), len(game), src, "fraction of the Game-phase IEIs"),
    ]
    if with_all_share:
        rows.append(
            _row(
                f"game_{tag}_fraction_of_all_ieis{suffix}", n / all_ieis, all_ieis, src,
                "fraction of the IEIs of all phases, Game and Rest",
            )
        )
    rows += [
        _row(f"game_{tag}_per_phase_min{suffix}", int(per_phase.min()), len(per_phase), src, "fewest in a Game phase"),
        _row(f"game_{tag}_per_phase_max{suffix}", int(per_phase.max()), len(per_phase), src, "most in a Game phase"),
        _row(
            f"game_{tag}_phases_present{suffix}", int((per_phase > 0).sum()), len(per_phase), src,
            "Game phases with at least one",
        ),
        _row(
            f"game_{tag}_share_channel_{channel}{suffix}",
            float((selected["channel"] == channel).mean()) if n else float("nan"),
            n, src, f"share on channel {channel}",
        ),
        _row(
            f"game_{tag}_share_within_{after_miss_s:g}s_after_miss{suffix}", within / n if n else float("nan"), n,
            f"{src};game_events.parquet", f"share whose second event falls within {after_miss_s:g} s of the last MISS",
        ),
    ]
    return rows


def band_samples(band_ms: list[float]) -> tuple[int, int]:
    """A band of intervals [lo, hi] ms, both bounds included, in whole
    samples: the first sample at or above lo and the last at or below hi,
    computed with exact decimal fractions so that a bound on the grid stays
    on it."""
    fs = Fraction(str(_SAMPLING_RATE_HZ))
    lo, hi = (Fraction(str(v)) * fs / 1000 for v in band_ms)
    return math.ceil(lo), math.floor(hi)


def short_iei_rows(
    events: pd.DataFrame, game_phases: pd.MultiIndex, misses: dict, cfg: dict, *, scope: str, suffix: str,
    with_below_rest: bool,
) -> list[dict[str, Any]]:
    """Short per-channel inter-event intervals in the Game phases, counted on
    the 40-us sample grid so that no bound depends on rounding: in the band
    of design.yaml `discussion.short_iei_ms` (bounds included) and, if
    asked, shorter than the shortest Rest interval. `events` holds the
    measuring-channel events of the scope."""
    ieis = inter_event_intervals(events)
    game, rest = ieis[ieis["phase"] != "REST"], ieis[ieis["phase"] == "REST"]
    rest_min = int(rest["iei_samples"].min())
    lo_ms, hi_ms = cfg["short_iei_ms"]
    lo, hi = band_samples(cfg["short_iei_ms"])
    khz = f"{_SAMPLING_RATE_HZ / 1000:g} kHz"
    set_kwargs = {
        "scope": scope, "suffix": suffix,
        "channel": int(cfg["short_iei_channel"]), "after_miss_s": float(cfg["after_miss_s"]),
    }
    src = "events.parquet"
    rows = [
        _row(
            f"rest_min_iei_samples{suffix}", rest_min, len(rest), src,
            f"shortest per-channel IEI in the Rest phases, {scope}, in samples at {khz}",
        ),
        _row(f"rest_min_iei_ms{suffix}", rest_min * 1000.0 / _SAMPLING_RATE_HZ, len(rest), src, "the same in ms"),
        *_interval_set_rows(
            game[(game["iei_samples"] >= lo) & (game["iei_samples"] <= hi)], game, len(ieis), game_phases, misses,
            tag="short_iei_" + f"{lo_ms:g}_{hi_ms:g}ms".replace(".", "p"),
            what=f"from {lo_ms:g} to {hi_ms:g} ms ({lo} to {hi} samples at {khz}, bounds included)",
            with_all_share=True, **set_kwargs,
        ),
    ]
    if with_below_rest:
        rows += _interval_set_rows(
            game[game["iei_samples"] < rest_min], game, len(ieis), game_phases, misses,
            tag="iei_below_rest_min", what=f"shorter than the shortest Rest IEI (fewer than {rest_min} samples)",
            with_all_share=False, **set_kwargs,
        )
    return rows


def build_campaign_descriptives(
    long_df: pd.DataFrame,
    motor_control: pd.DataFrame,
    electrode_role_rates: pd.DataFrame,
    spans: pd.DataFrame,
    events: pd.DataFrame,
    game_events: pd.DataFrame,
    cfg: dict,
    *,
    window_s: float,
    measuring_ids: list[int],
    feedback_ids: list[int],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """The rows of the campaign descriptives quoted in the manuscript, with no
    test, and the per-phase table of the two most active electrodes. The
    Hodges-Lehmann estimates are not here: `_paired_hl_rows` computes them,
    and `build_discussion_descriptives` calls it."""
    order = campaign_order(motor_control)
    full = long_df[long_df["window"] == "full"]
    lr = longest_rally_by_phase(full, order)
    roles = _measuring(electrode_role_rates, measuring_ids)
    two_electrodes = two_electrode_event_share(roles, measuring_ids)

    measuring = events[events["channel"].isin(measuring_ids)].merge(
        spans[[*_PHASE_KEYS, "t_first"]], on=_PHASE_KEYS, how="inner"
    )
    in_window = measuring[
        (measuring["timestamp_s"] >= measuring["t_first"]) & (measuring["timestamp_s"] < measuring["t_first"] + window_s)
    ]
    game_phases = pd.MultiIndex.from_frame(spans.loc[spans["phase"] != "REST", ["folder_utc", "phase"]])
    misses = {
        k: np.sort(g["timestamp_s"].to_numpy())
        for k, g in game_events[game_events["kind"] == "MISS"].groupby(["folder_utc", "phase"])
    }

    rows = [
        *fano_median_rows(full),
        *mobile_fraction_rows(motor_control),
        *page_rows(lr, cfg),
        *long_g2_rally_rows(motor_control, order, cfg),
        *rest_share_rows(roles, cfg),
        *two_electrode_rows(two_electrodes, roles, order, cfg),
        *feedback_rate_rows(roles, order, cfg, feedback_ids=feedback_ids, measuring_ids=measuring_ids),
        *exact_end_rows(spans, window_s, cfg),
        *short_iei_rows(
            in_window, game_phases, misses, cfg, scope=f"[t0, t0 + {window_s:g}) s", suffix="", with_below_rest=True
        ),
        *short_iei_rows(
            measuring, game_phases, misses, cfg, scope="whole recorded phase, tail included", suffix="_whole_phase",
            with_below_rest=False,
        ),
    ]
    return rows, two_electrodes


def check_session_numbers(cfg: dict, n_sessions: int) -> None:
    """Stop if design.yaml `discussion` names a session outside 1 to
    `n_sessions`, gives a range [a, b] with a > b, or asks for more last
    sessions than there are: such a group would hold fewer sessions than
    its name says."""
    motor = cfg["motor_sessions"]
    ranges = [motor["middle"]]
    ranges += [r for key in ("page_groups", "pair_groups", "feedback_periods") for r in cfg[key].values()]
    named = [motor["first"], cfg["ordering_first_sessions"], *(s for r in ranges for s in r)]
    named += [s for sessions in cfg["long_g2_rally_sessions"].values() for s in sessions]
    outside = sorted({int(s) for s in named if not 1 <= int(s) <= n_sessions})
    inverted = [list(r) for r in ranges if int(r[0]) > int(r[1])]
    if outside or inverted or not 1 <= int(motor["last"]) <= n_sessions:
        raise ValueError(
            f"s08_discussion_descriptives: design.yaml discussion does not fit the {n_sessions} sessions "
            f"(sessions outside 1-{n_sessions}: {outside}, ranges with a > b: {inverted}, "
            f"motor_sessions.last: {motor['last']})."
        )


def build_discussion_descriptives(
    window_diffs: pd.DataFrame,
    motor_control: pd.DataFrame,
    electrode_role_summary: pd.DataFrame,
    long_df: pd.DataFrame,
    cfg: dict,
    *,
    window_s: float,
) -> pd.DataFrame:
    order = campaign_order(motor_control)

    rows: list[dict[str, Any]] = []
    rows += _sign_count_rows(window_diffs)
    rows += _paired_hl_rows(
        window_diffs, metric="ace_ratio", phase_a="G1", which_a="T1", phase_b="G2", which_b="T1",
        label="ace_ratio_G2T1_minus_G1T1",
    )
    rows += _paired_hl_rows(
        window_diffs, metric="ace_ratio", phase_a="G1", which_a="T2", phase_b="G2", which_b="T1",
        label="ace_ratio_G2T1_minus_G1T2",
    )
    rows += _paired_hl_rows(
        window_diffs, metric="longest_rally", phase_a="G1", which_a="T1", phase_b="G2", which_b="T1",
        label="longest_rally_G2T1_minus_G1T1",
    )
    rows += _paired_hl_rows(
        window_diffs, metric="longest_rally", phase_a="G1", which_a="T2", phase_b="G2", which_b="T1",
        label="longest_rally_G2T1_minus_G1T2",
    )
    rows += _full_window_median_rows(long_df, window_s)
    rows += _motor_share_rows(electrode_role_summary, order)
    rows += _motor_control_group_rows(motor_control, order, cfg)

    return values_frame(rows)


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


def run(output_dir: Path, design: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the released tables of `output_dir` and return
    discussion_descriptives.csv and the per-phase table of the two most
    active electrodes."""
    diagnostics = output_dir / "diagnostics"
    window_diffs = pd.read_csv(diagnostics / "behaviour_window_differences.csv", float_precision="round_trip")
    motor_control = pd.read_csv(diagnostics / "motor_control.csv", float_precision="round_trip")
    electrode_role_summary = pd.read_csv(diagnostics / "electrode_role_summary.csv", float_precision="round_trip")
    electrode_role_rates = pd.read_csv(diagnostics / "electrode_role_rates.csv", float_precision="round_trip")
    long_df = pd.read_csv(output_dir / "long.csv", float_precision="round_trip")
    spans = phase_spans(output_dir)
    events = pd.read_parquet(output_dir / "events.parquet", columns=[*_PHASE_KEYS, "timestamp_s", "channel"])
    game_events = pd.read_parquet(output_dir / "game_events.parquet", columns=["folder_utc", "phase", "timestamp_s", "kind"])

    cfg = design["discussion"]
    check_session_numbers(cfg, len(campaign_order(motor_control)))
    window_s = float(design["windows"]["analysis_window_s"])
    existing = build_discussion_descriptives(
        window_diffs, motor_control, electrode_role_summary, long_df, cfg, window_s=window_s
    )
    channels = design["neural"]["channels"]
    rows, two_electrodes = build_campaign_descriptives(
        long_df, motor_control, electrode_role_rates, spans, events, game_events, cfg,
        window_s=window_s,
        measuring_ids=list(channels["measuring_ids"]),
        feedback_ids=list(channels["feedback_ids"]),
    )
    existing_rows = existing.to_dict("records")
    return values_frame(existing_rows + rows), two_electrodes


def main() -> None:
    """Run as `python cl1/s08_discussion_descriptives.py` after s01-s07.
    Writes diagnostics/discussion_descriptives.csv and
    diagnostics/two_electrode_event_share.csv."""
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)

    result, two_electrodes = run(_DEFAULT_OUTPUT_DIR, design)

    _DEFAULT_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _DEFAULT_DIAGNOSTICS_DIR / "discussion_descriptives.csv"
    result.to_csv(out_path, index=False, lineterminator="\n")
    two_electrodes.to_csv(_DEFAULT_DIAGNOSTICS_DIR / "two_electrode_event_share.csv", index=False, lineterminator="\n")
    print(f"s08_discussion_descriptives: wrote {len(result)} row(s) to {out_path}", flush=True)


if __name__ == "__main__":
    main()
