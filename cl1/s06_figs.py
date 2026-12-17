"""s06_figs - figures only.

Reads design.yaml, qc_resolution.yaml and saved output: manifest.parquet,
results.csv, long.csv, rally_durations.csv and, in output/diagnostics,
qc_session_note.csv, attempt_ledger.csv, registry_all.csv,
motor_control.csv, electrode_role_summary.csv, electrode_role_rates.csv,
neural_mr_coefficients.csv, neural_mr_rk_curves.csv and
behaviour_window_differences.csv. It imports neither `cl` nor another stage.
The figure functions take their tables as arguments, except
`fig_mr_diagnostics`, which reads its two from `diagnostics_dir`. The
Hodges-Lehmann estimates and intervals they draw come from results.csv.
They compute no test, only descriptive summaries such as medians and
quartiles.

Style: at least 300 dpi, Arial or Helvetica (or Liberation Sans, with the
metrics of Arial) at 8 pt, panel letters at 9 pt bold, at most 180 mm wide
(`save_figure` checks) and the colourblind-safe Okabe-Ito palette. Lines
are at least 0.5 pt wide (the grey per-session lines), most others 1 pt
(`_LINEWIDTH`).

The six figures of design.yaml `figures.main` and `figures.supplementary`
(FIGURE_PANEL_MAP.md lists every panel):

    Fig. 2                  campaign_and_qc          fig_campaign_and_qc
    Fig. 3                  behavioural_contrasts    fig_behavioural_contrasts
    Fig. 4                  event_stream_contrasts   fig_event_stream_contrasts
    Supplementary Fig. 1    mr_diagnostics           fig_mr_diagnostics
    Supplementary Fig. 2    stereotypy_and_motor     fig_stereotypy_and_motor
    Supplementary Fig. 3    rally_temporal_positions fig_rally_temporal_positions

Fig. 1 is the schematic of the experiment and is not drawn by the pipeline.
There is no behavioural figure by epoch, since the epochs are a neural
diagnostic and the design has no behavioural observable by epoch. There is
no Page panel either, since the Page test of order has no pseudomedian or
interval (design.yaml `figures.page_in_figures`).

No p-value, asterisk or significance threshold is drawn (design.yaml
`figures.p_in_figures`). An unbounded interval is not drawn as a point: the
text "CI unbounded, n = ..." takes its place (`_draw_estimate`,
`_draw_estimate_vertical`).

burst_rate and burst_participation are NA in a phase with fewer eligible
channels than the spatial minimum or with no estimable IBeIth (s04
`network_burst_na_reason`). They are not left out: Fig. 4a draws the
eligible channels of each primary session against the spatial minimums,
and the legend of the figure gives the reasons. The figure stops when a
session enters either contrast.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless: s06 is a script, never an interactive session

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from PIL import Image

_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
_DEFAULT_DIAGNOSTICS_DIR = _DEFAULT_OUTPUT_DIR / "diagnostics"
_DEFAULT_FIGURES_DIR = _DEFAULT_OUTPUT_DIR / "figures"
_DEFAULT_QC_RESOLUTION_PATH = Path(__file__).resolve().parent / "qc_resolution.yaml"
_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"

# The colourblind-safe Okabe-Ito palette.
_PHASE_COLORS = {"G1": "#0072B2", "REST": "#009E73", "G2": "#D55E00"}
_FLAG_MARKER_COLOR = "#000000"  # neutral: colour marks the phase only
_UNDETERMINED_COLOR = "#D55E00"
_COMPLETED_COLOR = "#009E73"
_VERMILION = "#D55E00"

_SESSION_AXIS_LABEL = "Session (campaign order)"
_ESTIMATE_AXIS_LABEL = "Hodges–Lehmann estimate, 95% CI"

# Display labels for the identifiers of the tables, so that no machine name
# appears in a title or on an axis.
_DISPLAY = {
    "hit_miss": "Average rally length (hits per miss)",
    "longest_rally": "Longest rally (hits)",
    "ace_ratio": "Ace fraction (zero-hit rallies)",
    "REST": "Rest",
    "fano": "Fano factor (population count, 1-s bins)",
    "branching_m": "Branching ratio m",
    "n_eligible": "Eligible channels (of 59)",
    "phase_duration_s": "Phase duration (s)",
    "max_same_position_run_session": "Ball-impact run (hits)",
    "paddle_plateau_z": "Paddle-plateau |z|",
    "long_dwell_z": "Long-dwell |z|",
    "ball_impact_run": "Ball-impact run (hits)",
    "paddle_impact_run": "Paddle-plateau (hits)",
    "endstop_fraction": "End-stop occupancy (fraction)",
    "MBI_command": "Motor-bias index, command (+1 all-up, −1 all-down)",
    "paddle_realized_move_index": "Realized-movement index",
    "t_start_rel_s": "Rally start time within the phase (s)",
    "rally_duration_s": "Rally duration (s)",
    "m_ts": "m, trial-separated (9 epochs)",
    "m_sm": "m, stationary-mean (9 epochs)",
}

# Display names of the contrasts of results.csv.
_CONTRAST_DISPLAY = {"G1": "G1", "G2": "G2", "REST": "Rest", "0.5*(dG1+dG2)-dREST": "½(ΔG1 + ΔG2) − ΔRest"}

_FONT_SIZE = 8
_PANEL_LETTER_SIZE = 9
_DPI = 300
_PRINT_WIDTH_MM = 180.0  # double-column print width
_MAX_SAVED_WIDTH_MM = 180.5  # save_figure stops on a wider figure
_SAVE_PAD_IN = 0.1
_LINEWIDTH = 1.0

# npj asks for one typeface, Arial or Helvetica, at about 8 pt. Liberation
# Sans has the metrics of Arial and stands in for it. main() stops when none
# of the three is installed, and a figure function called on its own (as in
# the tests) falls back to DejaVu Sans.
_FONT_PREFERENCE = ("Arial", "Helvetica", "Liberation Sans")


def _installed_journal_font() -> str | None:
    for name in _FONT_PREFERENCE:
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
        except ValueError:
            continue
        return name
    return None


_JOURNAL_FONT = _installed_journal_font()
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ([_JOURNAL_FONT] if _JOURNAL_FONT else []) + ["DejaVu Sans"],
    "font.size": _FONT_SIZE,
    # TrueType text in the PDF, so that the text stays text in a vector editor.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Linear range of the symlog axis of Supplementary Fig. 3 around zero: wide
# enough to give the aces (duration_s == 0, since a rally with no HIT starts
# and ends at its MISS) a band of their own, and narrow enough that the
# shortest rally with a hit (paddle travel and ball flight take well over
# 0.1 s) never falls inside it. A plotting choice, not an analysis constant.
_ACE_BAND_HI_S = 0.1


def _style_axes(ax) -> None:
    ax.tick_params(labelsize=_FONT_SIZE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(_LINEWIDTH)


def _panel_letter(ax, letter: str, x_figure: float | None = None) -> None:
    """Bold lowercase panel letter just outside the top-left corner of the
    axes. The offset is in points, so the letter keeps its distance from the
    corner whatever the height of the panel. `x_figure`, the figure-fraction
    x of the left edge of the column, lines the letter up with the other
    letters of the column when the axes start further right to leave room
    for row labels.
    """
    x = 0.0
    if x_figure is not None:
        pos = ax.get_position()
        x = (x_figure - pos.x0) / pos.width
    ax.annotate(letter, xy=(x, 1.0), xycoords="axes fraction", xytext=(-15.0, 13.0),
                textcoords="offset points", fontsize=_PANEL_LETTER_SIZE, fontweight="bold",
                va="bottom", ha="left", annotation_clip=False)


def _panel_letters_by_row(rows, letters: str) -> None:
    """Panel letters for a grid whose titles can run over several lines. The
    letters of a row are level, just above the top of its tallest title,
    which is measured at draw time, so call this once every title is set. A
    row with no title gets the letters of `_panel_letter`.
    """
    letter_iter = iter(letters)
    for row in rows:
        titles = [ax.title for ax in row if ax.get_title()]

        def _titles_top(renderer, titles=titles):
            return Bbox.union([t.get_window_extent(renderer) for t in titles])

        for ax in row:
            letter = next(letter_iter)
            if not titles:
                _panel_letter(ax, letter)
                continue
            ax.annotate(letter, xy=(0.0, 1.0), xycoords=("axes fraction", _titles_top), xytext=(-15.0, 1.0),
                        textcoords="offset points", fontsize=_PANEL_LETTER_SIZE, fontweight="bold",
                        va="bottom", ha="left", annotation_clip=False)


class QCResolutionError(RuntimeError):
    """Raised when `qc_resolution.yaml` is missing: the primary session set
    is a dated, versioned decision, so no figure is drawn as if nothing were
    flagged. The class of s05_stats, defined again here."""


def _load_qc_resolution(path: Path = _DEFAULT_QC_RESOLUTION_PATH) -> dict:
    if not path.exists():
        raise QCResolutionError(
            f"s06_figs: no QC resolution file at {path} (design.yaml "
            "qc.ball_qc.mad_zero_resolution: external_file_required). "
            "Stopping instead of rendering figures as if the primary "
            "session set were assumed rather than decided."
        )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _primary_sessions(session_qc: pd.DataFrame, resolution: dict) -> pd.Series:
    """Boolean mask of the sessions of `session_qc` not in
    `excluded_from_primary` of the QC resolution. It does not read
    `qc_session_note`, so an unresolved QC state is not read as nothing
    flagged.
    """
    excluded = set(resolution["excluded_from_primary"])
    return ~session_qc["folder_utc"].isin(excluded)


def _session_day_group_root(attempt_ledger: pd.DataFrame) -> pd.Series:
    """The session-day of each launch, as the first launch of its
    `relaunch_of` chain.

    Two launches on one UTC date (`session_day_utc`) are two session-days
    when the later one is not a relaunch (s01_extract
    `_build_attempt_ledger`), so grouping by date would merge them. A
    relaunch points to the previous launch of its day, and a launch that
    opens a session-day has no `relaunch_of`, so walking the chain needs no
    new column."""
    relaunch_of = dict(zip(attempt_ledger["folder_utc"], attempt_ledger["relaunch_of"]))

    def _root(folder: str) -> str:
        while True:
            parent = relaunch_of[folder]
            if pd.isna(parent):
                return folder
            folder = parent

    return attempt_ledger["folder_utc"].map(_root)


def _valid_branching_folders(neural_mr_coefficients: pd.DataFrame) -> set[str]:
    """The sessions that enter the branching_m contrast (design.yaml
    `neural.branching.contrast_policy`): those whose `case_table1` in
    neural_mr_coefficients.csv, written by s04, is A or D in all three
    phases. A is valid, and D, Poisson-compatible count statistics, is
    declared valid with m = 0 (design.yaml
    `neural.branching.case_policy_table1`). B, C and `not_estimable` do not
    enter. No test is recomputed. A session with a phase missing stops the
    figure: a missing row is not a case."""
    piv = neural_mr_coefficients.pivot(index="folder_utc", columns="phase", values="case_table1")[["G1", "REST", "G2"]]
    if piv.isna().any().any():
        raise ValueError(f"s06_figs: neural_mr_coefficients.csv lacks a phase for {sorted(piv.index[piv.isna().any(axis=1)])}.")
    mask = piv.apply(lambda row: all(v in ("A", "D") for v in row), axis=1)
    return set(piv.index[mask])


def _motor_electrode_count(electrode_role_rates: pd.DataFrame) -> tuple[int, int]:
    """The number of motor electrodes (`motor_up` and `motor_down`) and of
    measuring electrodes in each phase of electrode_role_rates.csv, for the
    label of Supplementary Fig. 2f. Stops unless every phase has the same
    two numbers."""
    counts = {
        (int(roles.isin(["motor_up", "motor_down"]).sum()), len(roles))
        for _, roles in electrode_role_rates.groupby(["folder_utc", "phase"])["role"]
    }
    if len(counts) != 1:
        raise ValueError(
            f"s06_figs: the phases of electrode_role_rates.csv have different numbers of motor and "
            f"measuring electrodes {sorted(counts)}, and Supplementary Fig. 2f has one label."
        )
    (count,) = counts
    return count


def _one_row(rows: pd.DataFrame) -> pd.Series:
    """The one results.csv row of an analysis. None or two stop the figure."""
    if len(rows) != 1:
        raise ValueError(f"s06_figs: expected one results.csv row, found {len(rows)}: {rows['analysis_id'].tolist()}")
    return rows.iloc[0]


def _draw_estimate(
    ax, y: float, row: pd.Series, color: str, *, fontsize: float | None = None, open_marker: bool = False
) -> None:
    """Draw one Hodges-Lehmann pseudomedian with its 95% interval at height
    `y` (Fig. 2j and the forests of Fig. 3). `open_marker` draws the point
    open.

    Three cases:
      * the estimate or a bound is NA (for example n_used = 0): a bold "NA",
        with no point and no bar
      * a bound is infinite (s05 `hodges_lehmann_ci_scan` gives ±Inf when the
        accepted region reaches past the Walsh averages): the text
        "CI unbounded, n = ...", not a point, which would look like the most
        precise estimate where there is least information
      * otherwise: point and error bar.
    """
    fontsize = _FONT_SIZE if fontsize is None else fontsize
    n_used = int(row["n_used"])
    has_estimate = pd.notna(row["estimate_HL"]) and pd.notna(row["ci95_lo"]) and pd.notna(row["ci95_hi"])
    if not has_estimate:
        ax.text(0.0, y, "NA", color=color, fontsize=fontsize, ha="center", va="center", fontweight="bold")
        return
    lo, hi = float(row["ci95_lo"]), float(row["ci95_hi"])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        ax.text(0.0, y, f"CI unbounded, n = {n_used}", color=color, fontsize=fontsize, ha="center", va="center")
        return
    hl = float(row["estimate_HL"])
    xerr = [[hl - lo], [hi - hl]]
    ax.errorbar(hl, y, xerr=xerr, fmt="o", color=color, markersize=3.5 if open_marker else 3, linewidth=_LINEWIDTH,
                capsize=2, elinewidth=_LINEWIDTH, markerfacecolor="white" if open_marker else color)


def _draw_estimate_vertical(ax, x: float, row: pd.Series, color: str, text_above: float = 0.0) -> None:
    """`_draw_estimate` for an estimate on the y axis at `x`, used by the
    Game − Rest column of Fig. 4b and c, with the same three cases. The "NA"
    and "CI unbounded" texts sit just above `text_above` (the highest dot of
    the column, at least 0), so that they cover neither the dots nor the
    zero line."""
    n_used = int(row["n_used"])
    has_estimate = pd.notna(row["estimate_HL"]) and pd.notna(row["ci95_lo"]) and pd.notna(row["ci95_hi"])
    text_position = {"xy": (x, text_above), "xytext": (0.0, 3.0), "textcoords": "offset points",
                     "ha": "center", "va": "bottom", "color": color, "fontsize": _FONT_SIZE}
    if not has_estimate:
        ax.annotate("NA", fontweight="bold", **text_position)
        return
    lo, hi = float(row["ci95_lo"]), float(row["ci95_hi"])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        ax.annotate(f"CI unbounded\nn = {n_used}", **text_position)
        return
    hl = float(row["estimate_HL"])
    yerr = [[hl - lo], [hi - hl]]
    ax.errorbar(x, hl, yerr=yerr, fmt="D", color=color, markersize=4, linewidth=_LINEWIDTH,
                capsize=2, elinewidth=_LINEWIDTH * 1.4, zorder=3)


def _set_session_axis(ax, n_sessions: int) -> None:
    """The campaign-order axis of `n_sessions` sessions: a tick every five
    0-based `session_order` positions, labelled with the 1-based session
    number, and one empty position on each side. The tables keep
    `session_order` 0-based."""
    positions = list(range(0, n_sessions, 5))
    ax.set_xticks(positions)
    ax.set_xticklabels([str(p + 1) for p in positions])
    ax.set_xlim(-1, n_sessions)


def _campaign_offsets(
    folders: Sequence[str], session_order_by_folder: dict[str, float], width: float = 0.6,
) -> dict[str, float]:
    """Horizontal offset of each folder in [-width/2, width/2], by campaign
    order. The offset carries no meaning and uses no random jitter, so two
    runs on the same input draw identical PNGs."""
    rank = {f: i for i, f in enumerate(sorted(folders, key=lambda f: session_order_by_folder[f]))}
    n = max(len(rank), 1)
    return {f: (i / max(n - 1, 1) - 0.5) * width for f, i in rank.items()}


# Fig. 2: campaign_and_qc


def fig_campaign_and_qc(
    long_full: pd.DataFrame,
    session_qc: pd.DataFrame,
    motor_control: pd.DataFrame,
    attempt_ledger: pd.DataFrame,
    registry_all_len: int,
    resolution: dict,
    manifest: pd.DataFrame,
    polarity: dict[str, float],
    results_df: pd.DataFrame,
    *,
    analysis_window_s: float,
) -> Figure:
    """Fig. 2: the campaign and its quality control, panels a-j.

    a - launch timeline: one marker per session-day on its date, a filled
        circle for a completed day and a cross for a day not completed. A
        session-day is the root of its `relaunch_of` chain
        (`_session_day_group_root`), so two session-days on one date are two
        markers, one above the other. Above and below the day row, a
        triangle marks each relaunch and a plus each recording error, so a
        completed day that absorbed a failed launch still shows it.
    b - for each session and phase, `phase_duration_s` as a stem cut at
        `analysis_window_s`, with the tail (`tail_s`) lighter on top and a
        dashed line at `analysis_window_s`.
    c, d, e - one behavioural metric per panel, G1, Rest and G2 as three
        lines over the sessions, with light shading on the sessions where
        the order predicted by the polarity holds (design.yaml
        `behaviour.polarity`). No session is highlighted: the QC-noted
        session is marked in Supplementary Fig. 2.
    f, g, h - one neutral bar per session: the ball-impact run
        (`max_same_position_run_session`), then the |z| of the paddle
        plateau and of the long dwell from `motor_control`, whose titles
        name the standardisation. There is no threshold line, and the
        campaign maximum alone is labelled. g and h mark the sessions
        excluded from the primary set, if any.
    i - funnel of campaign launches, session-days and analysed sessions. The
        figure stops when registry_all.csv and attempt_ledger.csv count
        different launches or when the launches minus the same-day
        relaunches are not the session-days of a. It also stops when a
        launch not analysed was stopped by neither the run-time limit nor a
        recording error. Panel a marks the recording errors.
    j - the difference in differences `0.5*(dG1+dG2)-dREST` of each
        behavioural metric, read from `results_df` for the primary set
        (filled) and for the sensitivity set of `resolution` (open), so that
        both numbers are visible. The figure stops when n_used of a set
        differs across the metrics, or when `resolution` does not declare
        exactly one sensitivity set.
    """
    metrics = ["hit_miss", "longest_rally", "ace_ratio"]
    ordered = session_qc.sort_values("session_order").copy()
    ordered["_date"] = pd.to_datetime(ordered["folder_utc"].str[:10])
    excluded_mask = ~_primary_sessions(ordered, resolution)
    any_excluded = bool(excluded_mask.any())

    n_analysis = int((attempt_ledger["termination_cause"] == "completed_analysed").sum())

    n_metrics = len(metrics)
    # Two columns at the print width, so that the figure and its legend fit
    # on one A4 page, as npj asks: a-e on the left, f-j on the right. The
    # axes are created in panel order, so `fig.axes` keeps it. i and j take
    # the right part of their row, leaving room for their row labels.
    fig = plt.figure(figsize=(_PRINT_WIDTH_MM / 25.4, 7.0))
    outer = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.95, bottom=0.065, wspace=0.30)
    left = outer[0].subgridspec(2 + n_metrics, 1, height_ratios=[1.2, 1.0] + [1.0] * n_metrics, hspace=0.95)
    # Rows 3 and 5 are empty spacers: room for the axis label of h and the
    # letter of i, and for the legend and the letter of j, above its axes.
    right = outer[1].subgridspec(7, 1, height_ratios=[0.62, 0.62, 0.62, 0.22, 0.9, 0.30, 2.15], hspace=0.95)
    ax_timeline = fig.add_subplot(left[0])
    ax_dur = fig.add_subplot(left[1])
    metric_axes = [fig.add_subplot(left[2 + i]) for i in range(n_metrics)]
    ax_f, ax_g, ax_h = (fig.add_subplot(right[i]) for i in range(3))
    funnel_ax = fig.add_subplot(right[4].subgridspec(1, 2, width_ratios=[0.30, 0.70], wspace=0.0)[1])
    ax_outlier = fig.add_subplot(right[6].subgridspec(1, 2, width_ratios=[0.34, 0.66], wspace=0.0)[1])
    right_column_x0 = ax_f.get_position().x0

    # a: attempt timeline
    # Every ledger row is a campaign launch; the filter on
    # session_day_outcome keeps the panel to the campaign session-days.
    in_design = attempt_ledger[attempt_ledger["session_day_outcome"] != "not_applicable"].copy()
    in_design["_group_root"] = _session_day_group_root(in_design)
    in_design["_date"] = pd.to_datetime(in_design["session_day_utc"])

    def _spread_same_date_markers(days: pd.DataFrame) -> pd.DataFrame:
        # Two session-days on the same calendar date are drawn one above the
        # other on that date. Side by side they overlap at the print width,
        # or one of them moves to another day.
        days = days.copy()
        rank = days.groupby("_date").cumcount()
        n_dup = days.groupby("_date")["_date"].transform("count")
        days["_plot_y"] = ((n_dup - 1) / 2.0 - rank) * 0.25
        return days

    days = _spread_same_date_markers(
        in_design.drop_duplicates("_group_root")[["_group_root", "session_day_outcome", "_date"]]
    )
    completed_days = days[days["session_day_outcome"] == "completed"]
    not_completed_days = days[days["session_day_outcome"] == "not_completed"]

    ax_timeline.scatter(completed_days["_date"], completed_days["_plot_y"], color=_COMPLETED_COLOR, marker="o",
                         s=16, zorder=3, label=f"completed day ({len(completed_days)})")
    ax_timeline.scatter(not_completed_days["_date"], not_completed_days["_plot_y"], color=_UNDETERMINED_COLOR,
                         marker="x", s=30, linewidths=1.3, zorder=3,
                         label=f"day not completed ({len(not_completed_days)})")

    relaunched = in_design[in_design["relaunch_of"].notna()]
    ax_timeline.scatter(relaunched["_date"], [0.45] * len(relaunched), color="#555555", marker="^",
                         s=12, zorder=3, label=f"relaunch ({len(relaunched)})")
    rec_errors = in_design[in_design["termination_cause"] == "recording_error_end_G1"]
    ax_timeline.scatter(rec_errors["_date"], [-0.45] * len(rec_errors), color=_UNDETERMINED_COLOR,
                         marker="+", s=26, linewidths=1.2, zorder=3, label=f"recording error ({len(rec_errors)})")

    ax_timeline.set_yticks([])
    ax_timeline.set_ylim(-1.0, 1.0)
    # The axis covers the campaign dates, with a tick every Saturday: short
    # labels that need no rotation.
    ax_timeline.set_xlim(in_design["_date"].min() - pd.Timedelta(days=1),
                          in_design["_date"].max() + pd.Timedelta(days=1))
    # English month names whatever the locale of the machine (not %b).
    months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    ax_timeline.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.SA))
    ax_timeline.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _pos: f"{mdates.num2date(x).day} {months[mdates.num2date(x).month - 1]}")
    )
    # The legend sits above the strip, so it never covers the data row (y=0).
    ax_timeline.legend(fontsize=_FONT_SIZE, frameon=False, ncol=2, loc="lower left",
                        bbox_to_anchor=(0.0, 1.0), borderaxespad=0.1, handletextpad=0.3, columnspacing=1.0)
    _style_axes(ax_timeline)
    _panel_letter(ax_timeline, "a")

    # b: durations and tails
    # manifest.parquet already has `session_order` (computed once, in s01).
    manifest26 = manifest[manifest["folder_utc"].isin(ordered["folder_utc"])].copy()
    width = 0.25
    for pi, (phase, color) in enumerate(_PHASE_COLORS.items()):
        sub = manifest26[manifest26["phase"] == phase].sort_values("session_order")
        x = sub["session_order"] + (pi - 1) * width
        base = np.minimum(sub["phase_duration_s"], analysis_window_s)
        ax_dur.vlines(x, 0.0, base, color=color, linewidth=1.2, alpha=0.9, label=_DISPLAY.get(phase, phase))
        ax_dur.vlines(x, base, base + sub["tail_s"].to_numpy(), color=color, linewidth=1.2, alpha=0.30)
    ax_dur.axhline(analysis_window_s, color="black", linewidth=_LINEWIDTH, linestyle="--")
    # The panel names its quantity in a short title; the dark/light and
    # dashed-line keys are in the legend of the figure. The phase colours,
    # shared by b-e, are keyed here.
    _set_session_axis(ax_dur, len(session_qc))
    ax_dur.set_title(_DISPLAY["phase_duration_s"], fontsize=_FONT_SIZE, loc="left")
    ax_dur.legend(fontsize=_FONT_SIZE, frameon=False, ncol=len(_PHASE_COLORS), loc="lower right",
                  bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1, handlelength=1.2, columnspacing=0.8,
                  handletextpad=0.3)
    _style_axes(ax_dur)
    _panel_letter(ax_dur, "b")

    # c/d/e: three behavioural metrics, one panel each
    for ax, metric, letter in zip(metric_axes, metrics, "cde"):
        pol = polarity[metric]
        order_phases = ("REST", "G1", "G2") if pol >= 0 else ("G2", "G1", "REST")
        pivot = ordered[["folder_utc", "session_order"]].copy()
        for phase in _PHASE_COLORS:
            m = long_full[(long_full["metric"] == metric) & (long_full["phase"] == phase)][["folder_utc", "value"]]
            pivot = pivot.merge(m.rename(columns={"value": phase}), on="folder_utc", how="left")
        pivot = pivot.sort_values("session_order")
        a, b, c = order_phases
        holds = (pivot[a] <= pivot[b]) & (pivot[b] <= pivot[c])
        for x0 in pivot.loc[holds.fillna(False), "session_order"]:
            ax.axvspan(x0 - 0.5, x0 + 0.5, color="#bbbbbb", alpha=0.35, zorder=0)
        for phase, color in _PHASE_COLORS.items():
            ax.plot(pivot["session_order"], pivot[phase], color=color, marker="o", markersize=2.0,
                     linewidth=_LINEWIDTH, label=_DISPLAY.get(phase, phase), zorder=2)
        # The title names the metric; the shading and the polarity are
        # explained in the legend of the figure.
        ax.set_title(_DISPLAY.get(metric, metric), fontsize=_FONT_SIZE, loc="left")
        _set_session_axis(ax, len(session_qc))
        _style_axes(ax)
        _panel_letter(ax, letter)
    metric_axes[-1].set_xlabel(_SESSION_AXIS_LABEL, fontsize=_FONT_SIZE)

    # f/g/h: three thin QC bar panels, one bar per session
    def _abs_z_by_session(column: str) -> np.ndarray:
        by_folder = motor_control.drop_duplicates("folder_utc").set_index("folder_utc")[column]
        return ordered["folder_utc"].map(by_folder).astype(float).abs().to_numpy()

    # f - the ball-impact run, all bars neutral: the QC-noted session is
    # marked only in Supplementary Fig. 2.
    obs = ordered["max_same_position_run_session"].astype(float).to_numpy()
    ax_f.bar(ordered["session_order"], obs, color="#777777", width=0.7)
    ax_f.set_ylim(0.0, max(float(obs.max()), 1.0) * 1.30)
    imax = int(np.argmax(obs))
    ax_f.text(ordered["session_order"].to_numpy()[imax], obs[imax], str(int(obs[imax])),
              ha="center", va="bottom", fontsize=_FONT_SIZE, color="#333333")
    # Only the quantity: the undefined gate and the absence of exclusions
    # are stated in the legend of the figure.
    ax_f.set_title(_DISPLAY["max_same_position_run_session"], fontsize=_FONT_SIZE, loc="left")
    ax_f.tick_params(labelbottom=False)
    _style_axes(ax_f)
    _panel_letter(ax_f, "f")

    for ax, column, title, letter in (
        (ax_g, "paddle_impact_run_z", _DISPLAY["paddle_plateau_z"], "g"),
        (ax_h, "immobile_max_run_z", _DISPLAY["long_dwell_z"], "h"),
    ):
        z_abs = _abs_z_by_session(column)
        # As in f: no threshold line and no colour for magnitude; the
        # campaign maximum is labelled.
        ax.bar(ordered["session_order"], z_abs, color="#777777", width=0.7)
        ax.set_ylim(0.0, max(float(np.nanmax(z_abs)), 1.0) * 1.30)
        imax_gh = int(np.argmax(z_abs))
        ax.text(ordered["session_order"].to_numpy()[imax_gh], z_abs[imax_gh], f"{z_abs[imax_gh]:.1f}",
                ha="center", va="bottom", fontsize=_FONT_SIZE, color="#333333")
        # The standardisation of the z (`*_z_scale`), as s07
        # `iglewicz_hoaglin_z` returned it.
        scale_column = f"{column}_scale"
        scales = sorted(set(motor_control[scale_column].astype(str)))
        ax.set_title(title + f" ({'/'.join(scales)}-standardised)", fontsize=_FONT_SIZE, loc="left")
        _style_axes(ax)
        _panel_letter(ax, letter)

    ax_g.tick_params(labelbottom=False)
    ax_h.set_xlabel(_SESSION_AXIS_LABEL, fontsize=_FONT_SIZE)

    if any_excluded:
        excl_x = ordered.loc[excluded_mask, "session_order"]
        for ax in (ax_g, ax_h):
            top = ax.get_ylim()[1]
            ax.scatter(excl_x, np.full(len(excl_x), top * 0.95), color="black", marker="x",
                       s=15, label="excluded from primary", zorder=5, clip_on=False)
            ax.legend(fontsize=_FONT_SIZE, frameon=False, loc="upper right")

    for ax in (ax_f, ax_g, ax_h):
        _set_session_axis(ax, len(session_qc))

    # i: funnel panel
    # Campaign launches -> session-days -> analysis sessions. `days` (panel
    # a) is the session-day grouping by relaunch chain; it is reused here so
    # that the two panels cannot disagree.
    n_launches = len(attempt_ledger)
    if registry_all_len != n_launches:
        raise ValueError(
            f"fig_campaign_and_qc: registry_all.csv has {registry_all_len} rows and attempt_ledger.csv "
            f"{n_launches}; both list the campaign launches and must agree."
        )
    n_relaunches = int(attempt_ledger["relaunch_of"].notna().sum())
    n_session_days = len(days)
    if n_launches - n_relaunches != n_session_days:
        raise ValueError(
            f"fig_campaign_and_qc: {n_launches} launches - {n_relaunches} same-day relaunches "
            f"!= {n_session_days} session-days."
        )
    causes = attempt_ledger["termination_cause"]
    n_time_limit = int(causes.str.startswith("run_time_limit_").sum())
    n_recording_error = int((causes == "recording_error_end_G1").sum())
    if n_time_limit + n_recording_error != n_launches - n_analysis:
        raise ValueError(
            "fig_campaign_and_qc: the launches not analysed are not all run-time-limited or recording "
            f"errors ({sorted(causes[causes != 'completed_analysed'].unique())})."
        )
    counts = [n_launches, n_session_days, n_analysis]
    labels = ["Campaign launches", "Session-days", "Analysed sessions"]
    ys = [2, 1, 0]
    # One neutral grey: blue and green mean G1 and Rest in panels b-e.
    funnel_ax.barh(ys, counts, color="#777777", height=0.55)
    # The counts and the relaunch note are offset in points from the bars,
    # not in data units, so that they keep their places whatever the counts.
    for yi, cnt in zip(ys, counts):
        funnel_ax.annotate(str(cnt), xy=(cnt, yi), xytext=(2.0, 0.0), textcoords="offset points",
                           va="center", fontsize=_FONT_SIZE)
    funnel_ax.annotate(
        f"− {n_relaunches} same-day\nrelaunch{'es' if n_relaunches != 1 else ''}", xy=(n_launches, 1.5),
        xytext=(14.0, 0.0), textcoords="offset points",
        va="center", fontsize=_FONT_SIZE, color="#333333",
    )
    funnel_ax.set_yticks(ys)
    funnel_ax.set_yticklabels(labels, fontsize=_FONT_SIZE)
    funnel_ax.set_xlim(0, n_launches * 2.1)  # room for the relaunch note right of the bars
    funnel_ax.set_xticks([])
    # The cause of each launch not analysed is checked above, and panel a
    # marks the recording errors.
    _style_axes(funnel_ax)
    funnel_ax.spines["bottom"].set_visible(False)
    _panel_letter(funnel_ax, "i", x_figure=right_column_x0)

    # j: the primary set and the sensitivity set
    # Both sets in one dark grey, since colour marks a phase in b-e: filled
    # for the primary set, open for the sensitivity set of qc_resolution.yaml.
    # No session is named, as in c, d and e.
    # The three metrics have different units, so each row is a child axes
    # with its own x scale, and the parent axes holds the row labels, the
    # legend and the x label.
    did_rows = results_df[(results_df["family"] == "did") & results_df["metric"].isin(metrics)]

    def _n_used(analysis_set: str) -> int:
        n = did_rows.loc[did_rows["analysis_set"] == analysis_set, "n_used"].astype(int).unique()
        if len(n) != 1:
            raise ValueError(f"fig_campaign_and_qc: n_used of {analysis_set} differs across metrics: {sorted(n)}")
        return int(n[0])

    sensitivity_sets = [s["name"] for s in resolution["sensitivities"]]
    if len(sensitivity_sets) != 1:
        raise ValueError(
            "fig_campaign_and_qc: panel j draws the primary set and one sensitivity set of "
            f"qc_resolution.yaml, which declares {sensitivity_sets}."
        )
    sensitivity_set = sensitivity_sets[0]
    outlier_sets = (
        ("primary", f"primary set (n = {_n_used('primary')})", False),
        (sensitivity_set, f"sensitivity set (n = {_n_used(sensitivity_set)})", True),
    )
    outlier_color = "#333333"
    # The bottom limit leaves room under the last row for its tick labels.
    y_lo, y_hi = -0.8, n_metrics - 0.45
    ax_outlier.set_ylim(y_lo, y_hi)
    for mi, metric in enumerate(metrics):
        y_base = n_metrics - 1 - mi
        row_centre = (y_base - y_lo) / (y_hi - y_lo)  # this row's label height, in axes fraction
        child_height = 0.30 / (y_hi - y_lo)
        child = ax_outlier.inset_axes([0.0, row_centre - child_height / 2, 1.0, child_height])
        bounds = [0.0]
        for offset, (analysis_set, _label, open_marker) in zip((0.2, -0.2), outlier_sets):
            row = results_df[
                (results_df["analysis_set"] == analysis_set) & (results_df["family"] == "did")
                & (results_df["metric"] == metric)
            ].iloc[0]
            _draw_estimate(child, offset, row, outlier_color, fontsize=_FONT_SIZE, open_marker=open_marker)
            bounds += [float(v) for v in (row["ci95_lo"], row["ci95_hi"]) if pd.notna(v) and np.isfinite(float(v))]
        lo, hi = min(bounds), max(bounds)
        pad = 0.08 * (hi - lo) if hi > lo else 1.0
        child.set_xlim(lo - pad, hi + pad)
        child.set_ylim(-0.6, 0.6)
        child.axvline(0.0, color="black", linewidth=_LINEWIDTH * 0.8, linestyle="-", zorder=0)
        child.set_yticks([])
        child.xaxis.set_major_locator(plt.MaxNLocator(nbins=5))
        _style_axes(child)
        child.spines["left"].set_visible(False)
    ax_outlier.set_yticks(range(n_metrics))
    ax_outlier.set_yticklabels([_DISPLAY.get(m, m).replace(" (", "\n(") for m in reversed(metrics)],
                                fontsize=_FONT_SIZE)
    ax_outlier.set_xticks([])
    ax_outlier.tick_params(axis="y", length=0)
    for spine in ax_outlier.spines.values():
        spine.set_visible(False)
    ax_outlier.set_xlabel("½(ΔG1 + ΔG2) − ΔRest\n" + _ESTIMATE_AXIS_LABEL, fontsize=_FONT_SIZE, labelpad=2)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=outlier_color,
                      markerfacecolor="white" if open_marker else outlier_color, label=label)
               for _, label, open_marker in outlier_sets]
    ax_outlier.legend(handles=handles, fontsize=_FONT_SIZE, frameon=False, loc="lower right",
                       bbox_to_anchor=(1.0, 1.0), ncol=1, handletextpad=0.3, borderaxespad=0.1)
    _panel_letter(ax_outlier, "j", x_figure=right_column_x0)
    return fig


# Fig. 3: behavioural_contrasts


def fig_behavioural_contrasts(
    results_df: pd.DataFrame,
    window_diffs: pd.DataFrame,
    metrics: Sequence[str],
    session_order_by_measure_id: dict[str, float],
    polarity: dict[str, float],
) -> Figure:
    """Fig. 3: the 12 behavioural contrasts of results.csv (within-phase G1,
    G2 and Rest, and the difference in differences, for each of the three
    metrics) as a 3 x 3 grid, one row per metric, so that each metric has
    its own x scale. No session is highlighted.

    Each row has three panels, lettered a-i row by row:
    - forest: Hodges-Lehmann estimate and 95% interval of each contrast.
    - trajectory: from `window_diffs` (behaviour_window_differences.csv,
      written by s05), the observed T1 median of each phase (filled, bar =
      IQR) and the tested within-phase change from it, T1 median + polarity *
      `estimate_HL`, with an open endpoint. The endpoint is an anchored
      change, not an observed T2 level, since the paired estimate need not
      equal the difference of the T1 and T2 medians. Each session is a thin
      grey line underneath.
    - differences: `delta_polarity` of `window_diffs`, polarity * (T2 - T1),
      for each session by campaign order, coloured by phase, with a dashed
      line at the `estimate_HL` of each phase (its interval is in the
      forest) and a solid zero line.
    `fig.axes[1::3]` and `[2::3]` select the trajectory and difference
    panels.
    """
    contrast_order = {"G1": 0, "G2": 1, "REST": 2, "0.5*(dG1+dG2)-dREST": 3}

    # The figure is 7.0 in wide, under the print width. save_figure pads the
    # drawn area by 0.1 in on each side and widens it to the print width, so
    # the saved figure is 180 mm wide all the same.
    fig, grid = plt.subplots(len(metrics), 3, figsize=(7.0, 2.3 * len(metrics)))
    fig.set_dpi(_DPI)
    letters = iter("abcdefghi")

    for mi, metric in enumerate(metrics):
        ax_forest, ax_traj, ax_diff = grid[mi]

        sub = results_df[
            (results_df["analysis_set"] == "primary")
            & (results_df["metric"] == metric)
            & (results_df["family"].isin(["intrarun", "did"]))
        ].copy()
        sub["_order"] = [contrast_order[c] for c in sub["contrast"]]
        sub = sub.sort_values("_order").reset_index(drop=True)
        y = np.arange(len(sub))[::-1]
        for yi, (_, r) in zip(y, sub.iterrows()):
            # Within-phase rows in the colour of their phase, as in b-i; the
            # difference in differences in the neutral colour of Fig. 2j.
            row_color = _PHASE_COLORS[r["contrast"]] if r["family"] == "intrarun" else "#333333"
            _draw_estimate(ax_forest, yi, r, row_color)
        # Solid, as in c, f, i and Fig. 2j: the dashed line of the legend is
        # the Hodges–Lehmann estimate of c, f and i.
        ax_forest.axvline(0.0, color="black", linewidth=_LINEWIDTH * 0.8, linestyle="-", zorder=0)
        ax_forest.set_yticks(y)
        ax_forest.set_yticklabels([_CONTRAST_DISPLAY.get(c, c) for c in sub["contrast"]], fontsize=_FONT_SIZE)
        ax_forest.set_xlabel(_ESTIMATE_AXIS_LABEL, fontsize=_FONT_SIZE)
        ax_forest.set_title(_DISPLAY.get(metric, metric), fontsize=_FONT_SIZE, loc="left")
        _style_axes(ax_forest)

        mwd = window_diffs[window_diffs["metric"] == metric]
        pol = polarity[metric]
        block = 3.0
        for pi, (phase, color) in enumerate(_PHASE_COLORS.items()):
            x0 = pi * block
            xT1, xT2 = x0, x0 + 1.6
            ax_traj.axvspan(x0 - 0.5, xT2 + 0.5, color=color, alpha=0.08, zorder=0)

            pwd = mwd[mwd["phase"] == phase].dropna(subset=["T1", "T2"])
            for _, prow in pwd.iterrows():
                ax_traj.plot([xT1, xT2], [prow["T1"], prow["T2"]], color="#aaaaaa",
                             linewidth=0.5, alpha=0.4, zorder=1)
            phase_row = _one_row(sub[(sub["family"] == "intrarun") & (sub["contrast"] == phase)])
            if not pwd.empty:
                med_t1 = float(pwd["T1"].median())
                q1_t1, q3_t1 = float(pwd["T1"].quantile(0.25)), float(pwd["T1"].quantile(0.75))
                # Filled: the observed T1 median, bar = IQR. Line and open
                # point: the tested change from it, not an observed T2 level.
                ax_traj.errorbar(xT1, med_t1, yerr=[[med_t1 - q1_t1], [q3_t1 - med_t1]], fmt="o", color=color,
                                  markersize=3.5, capsize=2, linewidth=_LINEWIDTH, elinewidth=_LINEWIDTH, zorder=4)
                if pd.notna(phase_row["estimate_HL"]):
                    endpoint = med_t1 + pol * float(phase_row["estimate_HL"])
                    ax_traj.plot([xT1, xT2], [med_t1, endpoint], color=color, linewidth=_LINEWIDTH * 1.6, zorder=3)
                    ax_traj.plot(xT2, endpoint, marker="o", markersize=4.5, markerfacecolor="none",
                                 markeredgecolor=color, markeredgewidth=1.3, linestyle="", zorder=4)
            ax_traj.text((xT1 + xT2) / 2, 1.01, _DISPLAY.get(phase, phase), transform=ax_traj.get_xaxis_transform(),
                        color=color, fontsize=_FONT_SIZE, fontweight="bold", ha="center", va="bottom")

            dsub = mwd[mwd["phase"] == phase].dropna(subset=["delta_polarity"]).copy()
            dsub["session_order"] = [session_order_by_measure_id[m] for m in dsub["measure_id"]]
            ax_diff.scatter(dsub["session_order"], dsub["delta_polarity"], s=7, color=color, alpha=0.7,
                             linewidths=0, zorder=2, label=_DISPLAY.get(phase, phase) if mi == 0 else None)
            if pd.notna(phase_row["estimate_HL"]):
                ax_diff.axhline(float(phase_row["estimate_HL"]), color=color,
                                 linewidth=_LINEWIDTH, linestyle="--", zorder=3)

        ax_traj.set_xticks([pi * block for pi in range(3)] + [pi * block + 1.6 for pi in range(3)])
        ax_traj.set_xticklabels(["T1", "T1", "T1", "T2", "T2", "T2"], fontsize=_FONT_SIZE)
        ax_traj.set_ylabel(_DISPLAY.get(metric, metric).split(" (")[0], fontsize=_FONT_SIZE)
        _style_axes(ax_traj)

        ax_diff.axhline(0.0, color="black", linewidth=_LINEWIDTH * 0.8, linestyle="-", zorder=0)
        _set_session_axis(ax_diff, len(session_order_by_measure_id))
        ax_diff.set_xlabel(_SESSION_AXIS_LABEL, fontsize=_FONT_SIZE)
        ax_diff.set_ylabel("Polarity-applied change, T2 − T1", fontsize=_FONT_SIZE)
        _style_axes(ax_diff)

        for ax in (ax_forest, ax_traj, ax_diff):
            _panel_letter(ax, next(letters))

    phase_handles, phase_labels = grid[0][2].get_legend_handles_labels()
    phase_handles.append(Line2D([0], [0], color="#555555", linestyle="--", linewidth=_LINEWIDTH))
    phase_labels.append("Hodges–Lehmann estimate")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    # markerscale: the dots of the difference panels are small, and at
    # their own size they would barely show in the legend.
    fig.legend(phase_handles, phase_labels, fontsize=_FONT_SIZE, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=4, markerscale=2.0)
    return fig


# Fig. 4: event_stream_contrasts


def fig_event_stream_contrasts(
    results_df: pd.DataFrame,
    long_full: pd.DataFrame,
    primary_folders: Sequence[str],
    neural_mr_coefficients: pd.DataFrame,
    session_order_by_folder: dict[str, float],
    spatial_min_primary: int,
    spatial_min_sens: int,
) -> Figure:
    """Fig. 4: the neural contrasts, as a 2 x 2 grid.

    a - one bar per primary session, its eligible channels (`n_eligible`
        of the burst_rate rows of `long_full`), with the primary and
        sensitivity spatial minimums as reference lines. The title states
        that the network bursts are estimable in no session, and the figure
        stops when a session enters the burst_rate or burst_participation
        contrast. The legend of the figure gives the reasons.
    b - fano: the three phases of each session as grey dots joined by a
        thin line, with the median and IQR of each phase in colour. A
        Game − Rest column shows the `0.5*(G1+G2)-REST` of each session,
        computed here from `long_full`, behind the estimate and interval of
        results.csv (`_draw_estimate_vertical`). The dots are spread by
        campaign order (`_campaign_offsets`).
    c - branching_m: the same with only the phases in case A or D, whose
        number is over each column. Only the sessions valid in all three
        phases are joined and enter the Game − Rest column
        (`_valid_branching_folders`).
    d - event_rate: the primary sessions as grey dots behind the median and
        IQR of each phase, descriptive (design.yaml `neural.event_rate.role`),
        with no contrast.
    """
    fig, axes = plt.subplots(2, 2, figsize=(_PRINT_WIDTH_MM / 25.4, 6.9))
    fig.set_dpi(_DPI)
    ax_elig, ax_fano = axes[0]
    ax_branch, ax_er = axes[1]

    primary = set(primary_folders)
    eligible_by_metric = {"branching_m": _valid_branching_folders(neural_mr_coefficients) & primary}
    # Validity of branching_m by phase (case_table1 A or D). s04 writes the
    # value of a phase in case B or C too, so panel c keeps the valid phases
    # by reading their case in neural_mr_coefficients.csv, not by testing
    # the value.
    valid_branching_by_phase: dict[str, set[str]] = {"G1": set(), "REST": set(), "G2": set()}
    for phase in valid_branching_by_phase:
        valid_branching_by_phase[phase] = set(
            neural_mr_coefficients[
                (neural_mr_coefficients["phase"] == phase)
                & (neural_mr_coefficients["case_table1"].isin(["A", "D"]))
            ]["folder_utc"]
        )

    # a: single channel-eligibility panel
    elig = (
        long_full[(long_full["metric"] == "burst_rate") & (long_full["folder_utc"].isin(primary))]
        .drop_duplicates("folder_utc")[["folder_utc", "n_eligible"]]
    )
    elig["session_order"] = [session_order_by_folder[f] for f in elig["folder_utc"]]
    elig = elig.sort_values("session_order")
    ax_elig.bar(elig["session_order"], elig["n_eligible"].astype(int), color="#777777", width=0.7)
    ax_elig.axhline(spatial_min_primary, color=_VERMILION, linewidth=_LINEWIDTH, linestyle="--",
                     label=f"primary minimum ({spatial_min_primary})")
    ax_elig.axhline(spatial_min_sens, color="#555555", linewidth=_LINEWIDTH, linestyle=":",
                     label=f"sensitivity minimum ({spatial_min_sens})")
    _set_session_axis(ax_elig, len(session_order_by_folder))
    ax_elig.set_xlabel(_SESSION_AXIS_LABEL, fontsize=_FONT_SIZE)
    ax_elig.set_ylabel(_DISPLAY["n_eligible"], fontsize=_FONT_SIZE)
    # Legend in the top-left corner, clear of the last bars.
    ax_elig.legend(fontsize=_FONT_SIZE, frameon=False, loc="upper left")

    # The panel states that the two network-burst contrasts are not
    # estimable, so a session that enters either of them stops the figure.
    # The reasons are given in the legend of the figure.
    for metric in ("burst_rate", "burst_participation"):
        r = _one_row(results_df[
            (results_df["analysis_set"] == "primary") & (results_df["family"] == "neural")
            & (results_df["metric"] == metric)
        ])
        if r["n_used"] != 0:
            raise ValueError(f"s06_figs: Fig. 4a states that {metric} is not estimable, but n_used = {r['n_used']}.")
    ax_elig.set_title(f"Network bursts estimable in 0 of {len(elig)} sessions", fontsize=_FONT_SIZE)
    _style_axes(ax_elig)

    # b/c: fano and branching_m, G1 · Rest · G2 · Game − Rest, with the paired
    # grammar of Fig. 3. For branching_m, a valid phase of a session that is
    # not valid in all three phases stays a dot, with no line. The zero line,
    # solid as in Figs. 2j and 3, spans the Game − Rest column only.
    xpos = {"G1": 0.0, "REST": 1.1, "G2": 2.2}
    xDelta = 3.6

    for ax, metric, full_line_folders in (
        (ax_fano, "fano", None),
        (ax_branch, "branching_m", eligible_by_metric["branching_m"]),
    ):
        row = _one_row(results_df[
            (results_df["analysis_set"] == "primary") & (results_df["family"] == "neural")
            & (results_df["metric"] == metric)
        ])

        piv = long_full[long_full["metric"] == metric].pivot(index="folder_utc", columns="phase", values="value")
        piv = piv.loc[sorted(primary), ["G1", "REST", "G2"]]
        if metric == "branching_m":
            for phase in ("G1", "REST", "G2"):
                piv[phase] = piv[phase].where(piv.index.isin(valid_branching_by_phase[phase]))
        lines = full_line_folders if full_line_folders is not None else set(
            piv.dropna(subset=["G1", "REST", "G2"]).index
        )

        offsets = _campaign_offsets(piv.index, session_order_by_folder)

        def _spread(folder: str, center: float) -> float:
            return center + offsets[folder]

        for folder, prow in piv.iterrows():
            vals = {p: prow[p] for p in ("G1", "REST", "G2")}
            if folder in lines and all(pd.notna(v) for v in vals.values()):
                ax.plot([_spread(folder, xpos[p]) for p in ("G1", "REST", "G2")],
                        [vals["G1"], vals["REST"], vals["G2"]],
                        color="#aaaaaa", linewidth=0.5, alpha=0.5, zorder=1)
            for p, v in vals.items():
                if pd.notna(v):
                    ax.scatter([_spread(folder, xpos[p])], [v], s=6, color="#999999",
                               alpha=0.6, linewidths=0, zorder=2)

        for phase, color in _PHASE_COLORS.items():
            vals = piv[phase].dropna()
            if not vals.empty:
                med, q1, q3 = float(vals.median()), float(vals.quantile(0.25)), float(vals.quantile(0.75))
                ax.errorbar(xpos[phase], med, yerr=[[med - q1], [q3 - med]], fmt="o", color=color,
                            markersize=5, capsize=3, linewidth=_LINEWIDTH, elinewidth=_LINEWIDTH, zorder=4)
            if metric == "branching_m":
                ax.text(xpos[phase], 1.02, f"n = {len(vals)}", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=_FONT_SIZE)

        delta_folders = full_line_folders if full_line_folders is not None else primary
        dpiv = piv.loc[sorted(delta_folders)]
        d = (0.5 * (dpiv["G1"] + dpiv["G2"]) - dpiv["REST"]).dropna()
        for folder, val in d.items():
            ax.scatter([_spread(folder, xDelta)], [val], s=8, color="#999999", alpha=0.6, linewidths=0, zorder=2)
        ax.hlines(0.0, xDelta - 0.4, xDelta + 0.4, color="black", linewidth=_LINEWIDTH * 0.8,
                  linestyle="-", zorder=0)
        # An "NA" or "CI unbounded" text goes above the highest dot of the
        # Game − Rest column (or 0).
        text_above = max(float(d.max()), 0.0) if not d.empty else 0.0
        _draw_estimate_vertical(ax, xDelta, row, "#333333", text_above=text_above)

        ax.set_xticks([xpos["G1"], xpos["REST"], xpos["G2"], xDelta])
        # Not "Δ": in Figs. 2 and 3 and in the Methods, Δ is T2 − T1.
        ax.set_xticklabels(["G1", _DISPLAY["REST"], "G2", "Game − Rest"], fontsize=_FONT_SIZE)
        # pad=16: branching_m's "n = ..." labels sit just above the axes
        # and would otherwise touch the title.
        ax.set_title(_DISPLAY.get(metric, metric), fontsize=_FONT_SIZE, pad=16 if metric == "branching_m" else 6)
        _style_axes(ax)

    # d: event_rate
    # Horizontal spread by campaign order, not random jitter, as in b and c.
    ax = ax_er
    er = long_full[(long_full["metric"] == "event_rate") & long_full["folder_utc"].isin(primary)]
    xs = list(range(len(_PHASE_COLORS)))
    for x, (phase, color) in zip(xs, _PHASE_COLORS.items()):
        phase_rows = er[er["phase"] == phase].dropna(subset=["value"])
        if phase_rows.empty:
            continue
        vals = phase_rows["value"]
        offsets = _campaign_offsets(phase_rows["folder_utc"], session_order_by_folder, width=0.24)
        xs_offset = x + phase_rows["folder_utc"].map(offsets).to_numpy()
        ax.scatter(xs_offset, vals, s=6, color="#999999", alpha=0.5, linewidths=0, zorder=1)
        med = float(vals.median())
        q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
        ax.errorbar(x, med, yerr=[[med - q1], [q3 - med]], fmt="o", color=color, markersize=4,
                    capsize=3, linewidth=_LINEWIDTH, elinewidth=_LINEWIDTH, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([_DISPLAY.get(p, p) for p in _PHASE_COLORS], fontsize=_FONT_SIZE)
    ax.set_title("Mean spike rate per measuring electrode (Hz)", fontsize=_FONT_SIZE)
    _style_axes(ax)

    _panel_letters_by_row(axes, "abcd")
    fig.tight_layout()
    return fig


# Supplementary Fig. 1: mr_diagnostics


def fig_mr_diagnostics(
    diagnostics_dir: Path, session_qc: pd.DataFrame, resolution: dict, *, bin_ms: int
) -> Figure:
    """Supplementary Fig. 1: the branching-ratio diagnostics.

    a - r_k by phase, median and IQR band over the sessions, with the
        exponential fit with offset, dashed: the median over the sessions of
        the fitted curves, k by k.
    b - the fit residuals (r_k - fit), median and IQR band.
    c - for each phase, the number of sessions in each validity case A-D
        (Wilting & Priesemann 2018, Supplementary Table 1), which explains
        the n of the branching_m contrast. A phase not estimable is in no
        bar.
    d - trial-separated against stationary-mean m over the 9 epochs of
        300 s, with the y = x line.

    Reads neural_mr_rk_curves.csv and neural_mr_coefficients.csv from
    `diagnostics_dir` and keeps the primary sessions of `session_qc` and
    `resolution`. `bin_ms`, the bin width in the lag labels of a and b, is
    design.yaml `neural.branching.bin_ms`, which main() passes.
    """
    diagnostics_dir = Path(diagnostics_dir)
    rk = pd.read_csv(diagnostics_dir / "neural_mr_rk_curves.csv", float_precision="round_trip")
    coef = pd.read_csv(diagnostics_dir / "neural_mr_coefficients.csv", float_precision="round_trip")

    primary_folders = session_qc.loc[_primary_sessions(session_qc, resolution), "folder_utc"]
    rk = rk[rk["folder_utc"].isin(primary_folders)]
    coef = coef[coef["folder_utc"].isin(primary_folders)]

    rk = rk.copy()
    rk["residual"] = rk["rk_full"] - rk["rk_full_fit_offset"]

    # Four panels in one row would be under 1.8 in wide each at the print
    # width, so they form a 2 x 2 grid, with `fig.axes` in panel order.
    fig, ((ax_rk, ax_resid), (ax_cases, ax_agree)) = plt.subplots(
        2, 2, figsize=(_PRINT_WIDTH_MM / 25.4, 6.9)
    )
    fig.set_dpi(_DPI)

    for phase, color in _PHASE_COLORS.items():
        phase_rk = rk[rk["phase"] == phase]
        if phase_rk.empty:
            continue
        by_k = phase_rk.groupby("k")
        med, q25, q75 = by_k["rk_full"].median(), by_k["rk_full"].quantile(0.25), by_k["rk_full"].quantile(0.75)
        fit_med = by_k["rk_full_fit_offset"].median()
        ax_rk.plot(med.index, med.values, color=color, linewidth=_LINEWIDTH, label=_DISPLAY.get(phase, phase))
        ax_rk.fill_between(med.index, q25.values, q75.values, color=color, alpha=0.2, linewidth=0)
        ax_rk.plot(fit_med.index, fit_med.values, color=color, linewidth=_LINEWIDTH, linestyle="--")

        rmed = by_k["residual"].median()
        rq25, rq75 = by_k["residual"].quantile(0.25), by_k["residual"].quantile(0.75)
        ax_resid.plot(rmed.index, rmed.values, color=color, linewidth=_LINEWIDTH, label=_DISPLAY.get(phase, phase))
        ax_resid.fill_between(rmed.index, rq25.values, rq75.values, color=color, alpha=0.2, linewidth=0)

        phase_coef = coef[coef["phase"] == phase].dropna(subset=["m_ts_epoch", "m_sm_epoch"])
        ax_agree.scatter(phase_coef["m_ts_epoch"], phase_coef["m_sm_epoch"], s=10, color=color,
                          alpha=0.6, linewidths=0, label=_DISPLAY.get(phase, phase))

    ax_rk.axhline(0.0, color="black", linewidth=_LINEWIDTH)
    ax_rk.set_xlabel(f"Lag k ({bin_ms}-ms bins)", fontsize=_FONT_SIZE)
    ax_rk.set_ylabel("Autocorrelation coefficient", fontsize=_FONT_SIZE)
    ax_rk.set_title("Autocorrelation of the population count", fontsize=_FONT_SIZE)
    rk_handles, rk_labels = ax_rk.get_legend_handles_labels()
    rk_handles.append(Line2D([0], [0], color="#555555", linestyle="--", linewidth=_LINEWIDTH))
    rk_labels.append("fit")
    ax_rk.legend(rk_handles, rk_labels, fontsize=_FONT_SIZE, frameon=False)

    ax_resid.axhline(0.0, color="black", linewidth=_LINEWIDTH)
    ax_resid.set_xlabel(f"Lag k ({bin_ms}-ms bins)", fontsize=_FONT_SIZE)
    ax_resid.set_ylabel("Residual, data − fit", fontsize=_FONT_SIZE)
    ax_resid.set_title("Fit residuals", fontsize=_FONT_SIZE)

    # The cases A-D (design.yaml `neural.branching.case_policy_table1`), one
    # group of bars per phase. Only the sessions in A or D in all three
    # phases enter the branching_m contrast.
    case_order = ["A", "B", "C", "D"]
    width = 0.25
    for pi, (phase, color) in enumerate(_PHASE_COLORS.items()):
        counts = coef[coef["phase"] == phase]["case_table1"].value_counts()
        heights = [int(counts.get(c, 0)) for c in case_order]
        xpos = np.arange(len(case_order)) + (pi - 1) * width
        ax_cases.bar(xpos, heights, width=width, color=color, label=_DISPLAY.get(phase, phase))
    ax_cases.set_xticks(range(len(case_order)))
    ax_cases.set_xticklabels(case_order, fontsize=_FONT_SIZE)
    ax_cases.set_xlabel("Validity case", fontsize=_FONT_SIZE)
    ax_cases.set_ylabel("Sessions", fontsize=_FONT_SIZE)
    ax_cases.yaxis.set_major_locator(MaxNLocator(integer=True))  # counts of sessions

    if not coef.empty:
        lo = float(np.nanmin([coef["m_ts_epoch"].min(), coef["m_sm_epoch"].min()]))
        hi = float(np.nanmax([coef["m_ts_epoch"].max(), coef["m_sm_epoch"].max()]))
        ax_agree.plot([lo, hi], [lo, hi], color="black", linewidth=_LINEWIDTH, linestyle="--")
    ax_agree.set_xlabel(_DISPLAY["m_ts"], fontsize=_FONT_SIZE)
    ax_agree.set_ylabel(_DISPLAY["m_sm"], fontsize=_FONT_SIZE)
    ax_agree.set_title("Epoch check", fontsize=_FONT_SIZE)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=c, label=_DISPLAY.get(p, p)) for p, c in _PHASE_COLORS.items()]
    ax_agree.legend(handles=handles, fontsize=_FONT_SIZE, frameon=False)

    for ax in (ax_rk, ax_resid, ax_cases, ax_agree):
        _style_axes(ax)
    _panel_letters_by_row(((ax_rk, ax_resid), (ax_cases, ax_agree)), "abcd")

    fig.tight_layout()
    return fig


# Supplementary Fig. 2: stereotypy_and_motor


def fig_stereotypy_and_motor(
    motor_control: pd.DataFrame,
    electrode_role_summary: pd.DataFrame,
    session_qc: pd.DataFrame,
    *,
    motor_electrodes: tuple[int, int],
) -> Figure:
    """Supplementary Fig. 2: stereotypy and motor control, one point per
    session and phase of `motor_control` (diagnostics/motor_control.csv).

    a - ball_impact_run by phase, spread by campaign order
        (`_campaign_offsets`).
    b - paddle_impact_run against endstop_fraction: whether a long paddle
        run coincides with the paddle at an end stop (design.yaml
        `qc.paddle_plateau.report_occupancy`). The flagged phases carry
        their `endstop_which`, as s07 classified it.
    c - ball_impact_run against paddle_impact_run (design.yaml
        `qc.joint_stereotypy`), with no threshold and an interpretation that
        is a hypothesis only (design.yaml
        `qc.joint_stereotypy.interpretation`). The phases flagged on the
        ball signal are ringed and labelled with their session number.
    d - `mobile_fraction = 1 - immobile_fraction`, with zero on the axis.
    e - `MBI_command` against `paddle_realized_move_index`, with the y = x
        diagonal, since the command is not the movement made.
    f - the share of spikes on the motor electrodes along the campaign, from
        `electrode_role_summary`, with no test. Its label "(n of N)" gives
        `motor_electrodes`, the motor and measuring electrodes of a phase,
        which main() counts in electrode_role_rates.csv
        (`_motor_electrode_count`).

    In a and b a neutral ring marks each phase flagged by s07
    (`ball_impact_run_flag`, `paddle_impact_run_flag`, design.yaml
    `qc.descriptive_z.phase_flag`). The flags are read, not computed, and
    exclude nothing. The legend of the figure names the standardisation of
    each z (`*_flag_scale`). d has no marker, and colour marks the phase
    only.
    """
    # Three columns would leave under 2.4 in per panel at the print width,
    # too narrow for these legends and labels, so the grid is 3 rows x 2
    # columns, short enough to leave room for the legend on the page.
    # `grid.flatten()` gives the panels in order a-f.
    fig, grid = plt.subplots(3, 2, figsize=(_PRINT_WIDTH_MM / 25.4, 7.5))
    fig.set_dpi(_DPI)
    # Panels a and d spread the points by campaign order, from `session_qc`.
    session_order_by_folder = dict(zip(session_qc["folder_utc"], session_qc["session_order"]))
    ax_ball, ax_paddle, ax_joint, ax_dwell, ax_mbi, ax_drift = grid.flatten()

    motor_control = motor_control.copy()
    motor_control["mobile_fraction"] = 1.0 - motor_control["immobile_fraction"]
    ball_flag = motor_control["ball_impact_run_flag"].astype(bool)
    paddle_flag = motor_control["paddle_impact_run_flag"].astype(bool)

    # Each panel draws one quantity, so one neutral ring over the flagged
    # point is enough.
    flag_label = "flagged phase"
    # Legend markers at about the size of the plotted points and ring.
    legend_handles = [Line2D([0], [0], marker="o", markersize=4.5, linestyle="", color=c, label=_DISPLAY.get(p, p))
                      for p, c in _PHASE_COLORS.items()]
    legend_handles += [
        Line2D([0], [0], marker="o", markersize=7, markeredgewidth=1.2, linestyle="", markerfacecolor="none",
               markeredgecolor=_FLAG_MARKER_COLOR, label=flag_label),
    ]
    # a: ball_impact_run levels
    ball_x = pd.Series(np.nan, index=motor_control.index)
    for phase, color in _PHASE_COLORS.items():
        sub = motor_control[motor_control["phase"] == phase]
        offsets = _campaign_offsets(sub["folder_utc"], session_order_by_folder, width=0.16)
        ball_x[sub.index] = list(_PHASE_COLORS).index(phase) + sub["folder_utc"].map(offsets).to_numpy()
        ax_ball.scatter(ball_x[sub.index], sub["ball_impact_run"], color=color, s=14, alpha=0.85, linewidths=0)
    ax_ball.scatter(ball_x[ball_flag], motor_control.loc[ball_flag, "ball_impact_run"], facecolors="none",
                     edgecolors=_FLAG_MARKER_COLOR, marker="o", s=50, linewidths=1.2, zorder=5)
    ax_ball.set_xticks(range(len(_PHASE_COLORS)))
    ax_ball.set_xticklabels([_DISPLAY.get(p, p) for p in _PHASE_COLORS], fontsize=_FONT_SIZE)
    ax_ball.set_ylabel("Ball-impact run\n(same-position hits)", fontsize=_FONT_SIZE)
    # In the empty band between the typical runs and the outlier, with
    # short handles so that the longest entry fits within the panel.
    ax_ball.legend(handles=legend_handles, fontsize=_FONT_SIZE, frameon=False, loc="center",
                   handlelength=1.0, handletextpad=0.5)
    _style_axes(ax_ball)
    _panel_letter(ax_ball, "a")

    # b: paddle_impact_run x endstop_fraction
    for phase, color in _PHASE_COLORS.items():
        sub = motor_control[motor_control["phase"] == phase]
        ax_paddle.scatter(sub["paddle_impact_run"], sub["endstop_fraction"], color=color, s=16,
                           alpha=0.75, linewidths=0)
    flagged_p = motor_control[paddle_flag]
    ax_paddle.scatter(flagged_p["paddle_impact_run"], flagged_p["endstop_fraction"],
                       facecolors="none", edgecolors=_FLAG_MARKER_COLOR, marker="o", s=50,
                       linewidths=1.2, zorder=5)
    # The labels are placed after `fig.tight_layout()` below, since the
    # collision check needs the final pixel geometry of the axes.
    endstop_flagged_rows = flagged_p.sort_values(["paddle_impact_run", "endstop_fraction"])
    # The whole 0-1 range of the fraction, with room above the top points
    # for their end-stop labels.
    ax_paddle.set_ylim(0.0, 1.05)
    ax_paddle.set_xlabel(_DISPLAY["paddle_impact_run"], fontsize=_FONT_SIZE)
    ax_paddle.set_ylabel(_DISPLAY["endstop_fraction"], fontsize=_FONT_SIZE)
    _style_axes(ax_paddle)
    _panel_letter(ax_paddle, "b")

    # c: joint stereotypy (design.yaml qc.joint_stereotypy)
    for phase, color in _PHASE_COLORS.items():
        sub = motor_control[motor_control["phase"] == phase]
        ax_joint.scatter(sub["ball_impact_run"], sub["paddle_impact_run"], color=color, s=16, alpha=0.65,
                         linewidths=0, label=_DISPLAY.get(phase, phase))
    for _, frow in motor_control[ball_flag].iterrows():
        bx, py = float(frow["ball_impact_run"]), float(frow["paddle_impact_run"])
        ax_joint.scatter([bx], [py], facecolors="none", edgecolors=_FLAG_MARKER_COLOR, marker="o", s=140,
                         linewidths=1.4, zorder=5)
        # Up and to the left of the point (ha="right"): a flagged point is at
        # the right edge of the data, and a label to its right would leave
        # the axes and widen the area that save_figure saves. The session
        # number is 1-based, as on the session axes.
        session = int(session_order_by_folder[frow["folder_utc"]]) + 1
        ax_joint.annotate(f"Session {session}, {_DISPLAY.get(frow['phase'], frow['phase'])}", (bx, py),
                          textcoords="offset points", xytext=(-8, 8), ha="right",
                          fontsize=_FONT_SIZE, color=_FLAG_MARKER_COLOR)
    ax_joint.set_xlabel(_DISPLAY["ball_impact_run"], fontsize=_FONT_SIZE)
    ax_joint.set_ylabel(_DISPLAY["paddle_impact_run"], fontsize=_FONT_SIZE)
    _style_axes(ax_joint)
    _panel_letter(ax_joint, "c")

    # d: mobile_fraction = 1 - immobile_fraction, zero visible
    for phase, color in _PHASE_COLORS.items():
        sub = motor_control[motor_control["phase"] == phase]
        offsets = _campaign_offsets(sub["folder_utc"], session_order_by_folder, width=0.16)
        x = list(_PHASE_COLORS).index(phase) + sub["folder_utc"].map(offsets).to_numpy()
        ax_dwell.scatter(x, sub["mobile_fraction"], color=color, s=14, alpha=0.85, linewidths=0)
    # Zero stays on the axis, but the top follows the data rather than 1.0:
    # the mobile fractions are small, and a 0-1 range would pack them into
    # the bottom of the panel.
    dwell_top = max(float(motor_control["mobile_fraction"].max()) * 1.2, 0.05)
    ax_dwell.set_ylim(0.0, dwell_top)
    ax_dwell.set_xticks(range(len(_PHASE_COLORS)))
    ax_dwell.set_xticklabels([_DISPLAY.get(p, p) for p in _PHASE_COLORS], fontsize=_FONT_SIZE)
    ax_dwell.set_ylabel("Mobile fraction of time", fontsize=_FONT_SIZE)
    _style_axes(ax_dwell)
    _panel_letter(ax_dwell, "d")

    # e: MBI_command vs paddle_realized_move_index, y = x diagonal
    for phase, color in _PHASE_COLORS.items():
        sub = motor_control[motor_control["phase"] == phase].dropna(
            subset=["MBI_command", "paddle_realized_move_index"]
        )
        ax_mbi.scatter(sub["MBI_command"], sub["paddle_realized_move_index"], color=color, s=16, alpha=0.65,
                       linewidths=0, label=_DISPLAY.get(phase, phase))
    ax_mbi.plot([-1.05, 1.05], [-1.05, 1.05], color="black", linewidth=_LINEWIDTH, linestyle="--")
    ax_mbi.set_xlim(-1.05, 1.05)
    ax_mbi.set_ylim(-1.05, 1.05)
    ax_mbi.set_xlabel(_DISPLAY["MBI_command"], fontsize=_FONT_SIZE)
    ax_mbi.set_ylabel(_DISPLAY["paddle_realized_move_index"], fontsize=_FONT_SIZE)
    ax_mbi.legend(fontsize=_FONT_SIZE, frameon=False)
    _style_axes(ax_mbi)
    _panel_letter(ax_mbi, "e")

    merged = electrode_role_summary.merge(
        session_qc[["folder_utc", "session_order"]], on="folder_utc", how="left"
    ).sort_values("session_order")
    for phase, color in _PHASE_COLORS.items():
        sub = merged[merged["phase"] == phase]
        ax_drift.plot(sub["session_order"], sub["motor_share"], color=color, linewidth=_LINEWIDTH * 1.5,
                      marker="o", markersize=3, label=_DISPLAY.get(phase, phase))
    # The same session ticks as every other campaign-order panel.
    _set_session_axis(ax_drift, len(session_qc))
    ax_drift.set_xlabel(_SESSION_AXIS_LABEL, fontsize=_FONT_SIZE)
    n_motor, n_measuring = motor_electrodes
    ax_drift.set_ylabel(f"Motor-electrode share of spikes\n({n_motor} of {n_measuring})", fontsize=_FONT_SIZE)
    _style_axes(ax_drift)
    _panel_letter(ax_drift, "f")

    fig.tight_layout()

    # endstop_which labels of panel b, placed greedily
    # For each flagged point, in the order of its values (not of the rows,
    # so two runs place the labels alike), the first offset whose label
    # overlaps no point and no label already placed is kept. Every offset
    # keeps the label next to its own ring (right, left, above, below, then
    # the corners), so that it is not read as a neighbour's.
    _endstop_offsets = [
        (6, 0, "left", "center"), (-6, 0, "right", "center"),
        (0, 6, "center", "bottom"), (0, -6, "center", "top"),
        (6, 6, "left", "bottom"), (-6, 6, "right", "bottom"),
        (6, -6, "left", "top"), (-6, -6, "right", "top"),
    ]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    marker_radius_px = renderer.points_to_pixels(4.0)
    marker_xy_px = ax_paddle.transData.transform(
        motor_control[["paddle_impact_run", "endstop_fraction"]].to_numpy()
    )
    placed_bboxes: list = [
        Bbox.from_bounds(px - marker_radius_px, py - marker_radius_px,
                          2 * marker_radius_px, 2 * marker_radius_px)
        for px, py in marker_xy_px
    ]
    for _, frow in endstop_flagged_rows.iterrows():
        xy = (frow["paddle_impact_run"], frow["endstop_fraction"])
        text = str(frow["endstop_which"])
        accepted_bbox = None
        for ox, oy, ha, va in _endstop_offsets:
            ann = ax_paddle.annotate(text, xy, textcoords="offset points", xytext=(ox, oy),
                                      ha=ha, va=va, fontsize=_FONT_SIZE)
            bbox = ann.get_window_extent(renderer=renderer)
            if not any(bbox.overlaps(pb) for pb in placed_bboxes):
                accepted_bbox = bbox
                break
            ann.remove()
        if accepted_bbox is None:
            # Every offset collides: the last one is kept, so the label is
            # never dropped.
            ox, oy, ha, va = _endstop_offsets[-1]
            ann = ax_paddle.annotate(text, xy, textcoords="offset points", xytext=(ox, oy),
                                      ha=ha, va=va, fontsize=_FONT_SIZE)
            accepted_bbox = ann.get_window_extent(renderer=renderer)
        placed_bboxes.append(accepted_bbox)

    return fig


# Supplementary Fig. 3: rally_temporal_positions


def fig_rally_temporal_positions(
    rally_durations: pd.DataFrame,
    time_axis_domain_s: tuple[float, float],
    t1_range: Sequence[float],
    t2_range: Sequence[float],
) -> Figure:
    """Supplementary Fig. 3: when the rallies happen and how long they last,
    descriptive, with no test. One panel per phase, with `t_start_rel_s`
    (from the t0 of the phase, as s02 writes it) on x and `duration_s` on a
    symlog y axis. A log axis cannot show the aces (duration_s == 0), and a
    linear one would squash every rally under the longest.
    `_ACE_BAND_HI_S` is the linear range of the symlog axis, shaded so that
    an ace is told apart from a short rally with hits. The y axis and the
    band start at -`_ACE_BAND_HI_S`, so that the aces are drawn whole,
    inside the band and above the axis line. The markers have one size,
    which encodes nothing. T1 and T2 are shaded bands with dotted lines at
    their inner edges, named over panel a.

    `time_axis_domain_s` (design.yaml `figures.time_axis_domain_s`) sets
    the x axes, so the tail after the analysis window is not drawn here
    (Fig. 2b draws it).
    """
    # Three panels side by side would be under 2.4 in wide each at the print
    # width, so the phases are three rows with a shared y axis, short enough
    # to leave room for the legend on the page.
    fig, axes = plt.subplots(3, 1, figsize=(_PRINT_WIDTH_MM / 25.4, 2.4 * 3), sharey=True)
    fig.set_dpi(_DPI)
    for letter, (ax, (phase, color)) in zip("abc", zip(axes, _PHASE_COLORS.items())):
        sub = rally_durations[rally_durations["phase"] == phase]
        ax.axvspan(t1_range[0], t1_range[1], color="#bbbbbb", alpha=0.25, zorder=0)
        ax.axvspan(t2_range[0], t2_range[1], color="#bbbbbb", alpha=0.25, zorder=0)
        ax.axvline(t1_range[1], color="black", linewidth=_LINEWIDTH * 0.7, linestyle=":", zorder=1)
        ax.axvline(t2_range[0], color="black", linewidth=_LINEWIDTH * 0.7, linestyle=":", zorder=1)
        ax.scatter(sub["t_start_rel_s"], sub["duration_s"], s=6.0, color=color, alpha=0.35, linewidths=0, zorder=2)
        ax.set_xlim(*time_axis_domain_s)
        ax.axhspan(-_ACE_BAND_HI_S, _ACE_BAND_HI_S, color="#dddddd", alpha=0.6, zorder=0)
        ax.set_yscale("symlog", linthresh=_ACE_BAND_HI_S, linscale=0.3)
        ax.set_ylim(bottom=-_ACE_BAND_HI_S)
        ax.set_yticks([0, 1, 10, 100, 1000])
        ax.set_yticklabels(["0", "1", "10", "100", "1000"], fontsize=_FONT_SIZE)
        ax.set_title(_DISPLAY.get(phase, phase), fontsize=_FONT_SIZE)
        _style_axes(ax)
        _panel_letter(ax, letter)
    for name, (start, end) in (("T1", t1_range), ("T2", t2_range)):
        axes[0].text((start + end) / 2, 1.01, name, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=_FONT_SIZE)
    axes[0].set_ylabel(_DISPLAY["rally_duration_s"], fontsize=_FONT_SIZE)
    axes[-1].set_xlabel(_DISPLAY["t_start_rel_s"], fontsize=_FONT_SIZE)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, png_path: Path) -> None:
    """Write the figure as an RGB PNG at _DPI and as a vector PDF beside it.

    The saved area is the tight bounding box of everything drawn, panel
    letters and labels outside the axes included, padded by _SAVE_PAD_IN on
    each side and widened on both sides to at least _PRINT_WIDTH_MM, so the
    PNG has at least 300 dpi at the print width. A saved area wider than
    _MAX_SAVED_WIDTH_MM raises ValueError instead: printed at 180 mm it would
    be scaled down, and its 8 pt text with it.
    """
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(_SAVE_PAD_IN)
    min_width_in = (math.ceil(_PRINT_WIDTH_MM / 25.4 * _DPI) + 1) / _DPI  # whole pixels, rounding-safe
    if bbox.width < min_width_in:
        extra = (min_width_in - bbox.width) / 2.0
        bbox = Bbox.from_extents(bbox.x0 - extra, bbox.y0, bbox.x1 + extra, bbox.y1)
    if bbox.width * 25.4 > _MAX_SAVED_WIDTH_MM:
        raise ValueError(
            f"s06_figs: {png_path.name} would be {bbox.width * 25.4:.1f} mm wide, beyond the "
            f"{_PRINT_WIDTH_MM:.0f} mm print width: a text or a panel reaches past the layout."
        )
    fig.savefig(png_path, dpi=_DPI, bbox_inches=bbox)
    with Image.open(png_path) as png:  # matplotlib writes RGBA, the journal asks for RGB
        rgb = png.convert("RGB")
    rgb.save(png_path, dpi=(_DPI, _DPI))
    fig.savefig(png_path.with_suffix(".pdf"), bbox_inches=bbox)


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
    """Run as `python cl1/s06_figs.py`, with no arguments, after s01 to s05
    and s07. Reads design.yaml, qc_resolution.yaml and the saved tables of
    `_DEFAULT_OUTPUT_DIR` and `_DEFAULT_DIAGNOSTICS_DIR`, and writes a PNG
    and a PDF of each figure to `_DEFAULT_FIGURES_DIR`.

    Stops first if none of `_FONT_PREFERENCE` is installed, rather than
    drawing the figures in another typeface. It also stops on a
    manifest.parquet of another code tree or design.yaml, when
    qc_resolution.yaml is missing and when the figures differ from
    design.yaml `figures.main` and `figures.supplementary`.
    """
    if _JOURNAL_FONT is None:
        raise RuntimeError(
            "s06_figs: none of Arial, Helvetica or Liberation Sans is installed, and the figures "
            "must use Arial or Helvetica. Install one (Liberation Sans, with the metrics of Arial, "
            "is the fonts-liberation package on Debian and Ubuntu) and run s06 again; a font "
            "installed after matplotlib built its font cache appears once that cache is deleted."
        )
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    figures_cfg = design["figures"]
    windows_cfg = design["windows"]
    polarity = design["behaviour"]["polarity"]

    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)

    long_df = pd.read_csv(_DEFAULT_OUTPUT_DIR / "long.csv", float_precision="round_trip")
    rally_durations = pd.read_csv(_DEFAULT_OUTPUT_DIR / "rally_durations.csv", float_precision="round_trip")
    results_df = pd.read_csv(_DEFAULT_OUTPUT_DIR / "results.csv", float_precision="round_trip")
    session_qc = pd.read_csv(_DEFAULT_DIAGNOSTICS_DIR / "qc_session_note.csv", float_precision="round_trip")
    attempt_ledger = pd.read_csv(_DEFAULT_DIAGNOSTICS_DIR / "attempt_ledger.csv", float_precision="round_trip")
    registry_all_len = len(pd.read_csv(_DEFAULT_DIAGNOSTICS_DIR / "registry_all.csv", float_precision="round_trip"))
    motor_control = pd.read_csv(_DEFAULT_DIAGNOSTICS_DIR / "motor_control.csv", float_precision="round_trip")
    electrode_role_summary = pd.read_csv(
        _DEFAULT_DIAGNOSTICS_DIR / "electrode_role_summary.csv", float_precision="round_trip"
    )
    electrode_role_rates = pd.read_csv(
        _DEFAULT_DIAGNOSTICS_DIR / "electrode_role_rates.csv", float_precision="round_trip"
    )
    neural_mr_coefficients = pd.read_csv(
        _DEFAULT_DIAGNOSTICS_DIR / "neural_mr_coefficients.csv", float_precision="round_trip"
    )
    # Written by s05: the trajectory and difference panels of Fig. 3 read
    # it and recompute nothing.
    window_diffs = pd.read_csv(
        _DEFAULT_DIAGNOSTICS_DIR / "behaviour_window_differences.csv", float_precision="round_trip"
    )

    print(f"Loading QC resolution from {_DEFAULT_QC_RESOLUTION_PATH} ...", flush=True)
    resolution = _load_qc_resolution(_DEFAULT_QC_RESOLUTION_PATH)

    _DEFAULT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    long_full = long_df[long_df["window"] == "full"]
    behaviour_metrics = design["behaviour"]["metrics"]
    time_axis_domain_s = tuple(figures_cfg["time_axis_domain_s"])
    primary_folders = session_qc.loc[_primary_sessions(session_qc, resolution), "folder_utc"].tolist()

    session_order_by_folder = dict(zip(session_qc["folder_utc"], session_qc["session_order"]))
    manifest_dedup = manifest.drop_duplicates("folder_utc")
    session_order_by_measure_id = dict(zip(
        manifest_dedup["measure_id"], manifest_dedup["folder_utc"].map(session_order_by_folder)
    ))
    net_cfg = design["neural"]["burst_logIEI"]["network_burst"]
    n_channels = design["neural"]["channels"]["nominal_denominator"]
    spatial_min_primary = round(net_cfg["spatial_min_frac"] * n_channels)
    spatial_min_sens = net_cfg["spatial_min_sens_channels"]

    figures: dict[str, Figure] = {
        "campaign_and_qc": fig_campaign_and_qc(
            long_full, session_qc, motor_control, attempt_ledger, registry_all_len, resolution,
            manifest, polarity, results_df, analysis_window_s=float(windows_cfg["analysis_window_s"]),
        ),
        "behavioural_contrasts": fig_behavioural_contrasts(
            results_df, window_diffs, behaviour_metrics, session_order_by_measure_id, polarity,
        ),
        "event_stream_contrasts": fig_event_stream_contrasts(
            results_df, long_full, primary_folders, neural_mr_coefficients,
            session_order_by_folder, spatial_min_primary, spatial_min_sens,
        ),
        "mr_diagnostics": fig_mr_diagnostics(
            _DEFAULT_DIAGNOSTICS_DIR, session_qc, resolution, bin_ms=design["neural"]["branching"]["bin_ms"],
        ),
        "stereotypy_and_motor": fig_stereotypy_and_motor(
            motor_control, electrode_role_summary, session_qc,
            motor_electrodes=_motor_electrode_count(electrode_role_rates),
        ),
        "rally_temporal_positions": fig_rally_temporal_positions(
            rally_durations, time_axis_domain_s, windows_cfg["t1"], windows_cfg["t2"],
        ),
    }
    expected_names = set(figures_cfg["main"]) | set(figures_cfg["supplementary"])
    if set(figures) != expected_names:
        raise AssertionError(
            f"s06_figs.main(): figure set {sorted(figures)} does not match "
            f"design.yaml figures.main+supplementary {sorted(expected_names)} "
            "(exactly the six declared figures, no more, no less)."
        )

    for name, fig in figures.items():
        path = _DEFAULT_FIGURES_DIR / f"{name}.png"
        save_figure(fig, path)
        plt.close(fig)
        print(f"s06_figs: wrote {path} and {path.with_suffix('.pdf').name}", flush=True)

    print(f"s06_figs: wrote {len(figures)} figure(s) to {_DEFAULT_FIGURES_DIR}.")


if __name__ == "__main__":
    main()
