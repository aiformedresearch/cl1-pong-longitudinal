# FIGURE_PANEL_MAP

One row per lettered panel of the six figures that `s06_figs.py` writes to
`cl1/output/figures/` (design.yaml `figures.main` and `figures.supplementary`),
each as PNG and PDF. "Quantity" is what one mark encodes; "source" and
"columns" are the saved tables and columns the panel reads. A panel computes
at most descriptive summaries of them, such as medians and quartiles. Column
meanings are in
[`CODEBOOK.md`](CODEBOOK.md). Fig. 1 is the schematic of the experiment and is
not drawn by the pipeline. Every figure is at most 180 mm wide, the
double-column print width (`save_figure` stops on a wider one), with 8 pt
text in Arial or Helvetica (Liberation Sans where neither is installed).

## Fig. 2 - `campaign_and_qc.png` (`fig_campaign_and_qc`)

Two columns: a-e on the left, f-j on the right.

| panel | quantity | source | columns |
|---|---|---|---|
| a | Launch timeline at session-day grain (30 session-days, a session-day being the root of its `relaunch_of` chain): filled circle = completed day, cross = day not completed; above and below, a triangle per relaunch and a plus per recording error. Axis: the campaign dates | `diagnostics/attempt_ledger.csv` | `folder_utc`, `session_day_utc`, `session_day_outcome`, `termination_cause`, `relaunch_of` |
| b | Duration of each session and phase (dark, cut at 2,700 s) and its tail (light) | `manifest.parquet` | `folder_utc`, `phase`, `session_order`, `phase_duration_s`, `tail_s` |
| c, d, e | One behavioural metric per panel (`hit_miss`, `longest_rally`, `ace_ratio`): G1, Rest, G2 as three lines over the sessions; light shading where the order predicted by the polarity holds | `long.csv` (window `full`) | `folder_utc`, `phase`, `metric`, `value`; design.yaml `behaviour.polarity` |
| f | Bar per session: longest same-position ball-impact run (neutral colour, no threshold line) | `diagnostics/qc_session_note.csv` | `folder_utc`, `session_order`, `max_same_position_run_session` |
| g | Bar per session: \|z\| of the paddle plateau; the title names the standardisation | `diagnostics/motor_control.csv` | `folder_utc`, `paddle_impact_run_z`, `paddle_impact_run_z_scale` |
| h | Bar per session: \|z\| of the long dwell; the title names the standardisation | `diagnostics/motor_control.csv` | `folder_utc`, `immobile_max_run_z`, `immobile_max_run_z_scale` |
| i | Funnel: campaign launches (35) -> session-days (30) -> analysed sessions (26), with the counts at the bar ends and no x axis; a note on the 5 same-day relaunches; the figure stops unless each of the 9 launches not analysed is a run-time-limit stop (7) or a recording error (2) in the ledger, and the recording errors are marked in a | `diagnostics/registry_all.csv` (row count), `diagnostics/attempt_ledger.csv` | row counts, `relaunch_of`, `termination_cause` |
| j | Difference in differences `0.5*(dG1+dG2)-dREST` of each behavioural metric (HL estimate and 95% CI), filled for `primary` (26 sessions, pong_013 included), open for `sens_excl_pong013` (25 sessions); one row per metric, each on its own x scale | `results.csv` | `analysis_set`, `family`, `metric`, `estimate_HL`, `ci95_lo`, `ci95_hi`, `n_used` |

## Fig. 3 - `behavioural_contrasts.png` (`fig_behavioural_contrasts`)

A 3 x 3 grid: one row per metric (`hit_miss`: a-c, `longest_rally`: d-f,
`ace_ratio`: g-i), each with a forest, a trajectory and a difference panel.

| panel | quantity | source | columns |
|---|---|---|---|
| a, d, g (forest) | HL estimate (point) and 95% CI (bar) of each contrast: within-phase G1, G2, Rest, each in its phase colour, and the difference in differences in dark grey | `results.csv` (`analysis_set` `primary`) | `metric`, `family`, `contrast`, `estimate_HL`, `ci95_lo`, `ci95_hi` |
| b, e, h (trajectory) | Observed T1 median of each phase (filled point, bar = IQR), and the tested within-phase change from it (open endpoint = T1 median + polarity x `estimate_HL`); grey lines: each session's T1 -> T2 | `diagnostics/behaviour_window_differences.csv`, `results.csv` | `metric`, `phase`, `measure_id`, `T1`, `T2`; `estimate_HL` |
| c, f, i (differences) | Each session's change T2 - T1 after polarity, by campaign order, coloured by phase; dashed line at each phase's `estimate_HL`; solid zero line | `diagnostics/behaviour_window_differences.csv`, `results.csv` | `measure_id`, `phase`, `delta_polarity`; `estimate_HL` |

## Fig. 4 - `event_stream_contrasts.png` (`fig_event_stream_contrasts`)

| panel | quantity | source | columns |
|---|---|---|---|
| a | Bar per session: eligible channels, with the primary (12) and sensitivity (5) spatial minima; the verdict for burst_rate and burst_participation as the panel title (the reasons are in the legend of the figure) | `long.csv` (window `full`, metric `burst_rate`), `results.csv` | `folder_utc`, `n_eligible`; `n_used` |
| b | `fano`: each session's G1, Rest, G2 (grey, joined) and the Game − Rest column, `0.5*(G1+G2)-REST`; median and IQR per phase; HL estimate and CI of the contrast | `long.csv` (metric `fano`), `results.csv` | `folder_utc`, `phase`, `value`; `estimate_HL`, `ci95_lo`, `ci95_hi` |
| c | `branching_m`: the same, with only the phases in case A or D, and only the 5 sessions valid in all three phases joined and in the Game − Rest column | `long.csv` (metric `branching_m`), `diagnostics/neural_mr_coefficients.csv`, `results.csv` | `folder_utc`, `phase`, `value`; `case_table1`; `estimate_HL`, `ci95_lo`, `ci95_hi` |
| d | `event_rate`: each primary session (grey) behind the median and IQR of each phase; descriptive, no test | `long.csv` (metric `event_rate`) | `folder_utc`, `phase`, `value` |

## Supplementary Fig. 1 - `mr_diagnostics.png` (`fig_mr_diagnostics`)

| panel | quantity | source | columns |
|---|---|---|---|
| a | r_k of each phase: median over the sessions (line) and IQR band; dashed: the exponential fit with offset, as the median over the sessions of the per-session fitted curves, lag by lag (not a fit of the median r_k curve) | `diagnostics/neural_mr_rk_curves.csv` | `folder_utc`, `phase`, `k`, `rk_full`, `rk_full_fit_offset` |
| b | Residual `rk_full - rk_full_fit_offset`: median and IQR band per phase | `diagnostics/neural_mr_rk_curves.csv` | the two columns above |
| c | Number of sessions in each validity case A-D (Wilting & Priesemann 2018, Supplementary Table 1), one group of bars per phase | `diagnostics/neural_mr_coefficients.csv` | `folder_utc`, `phase`, `case_table1` |
| d | Trial-separated against stationary-mean m over the 9 epochs, with the y = x line | `diagnostics/neural_mr_coefficients.csv` | `phase`, `m_ts_epoch`, `m_sm_epoch` |

## Supplementary Fig. 2 - `stereotypy_and_motor.png` (`fig_stereotypy_and_motor`)

The marker over a point is the per-phase flag of s07 (|z| > 3.5 and above the
upper Tukey fence, per phase and per signal, no propagation): a neutral black
ring, since colour marks the phase only.

| panel | quantity | source | columns |
|---|---|---|---|
| a | `ball_impact_run` per phase, spread by campaign order; ring on the flagged phase (pong_013 REST); the legend of the figure names the standardisation | `diagnostics/motor_control.csv` | `folder_utc`, `phase`, `ball_impact_run`, `ball_impact_run_flag` |
| b | `paddle_impact_run` against `endstop_fraction`; rings on the flagged phases (pong_016 G1, pong_020 G1, REST and G2, pong_023 REST), labelled with `endstop_which` | `diagnostics/motor_control.csv` | `paddle_impact_run`, `endstop_fraction`, `endstop_which`, `paddle_impact_run_flag` |
| c | `ball_impact_run` against `paddle_impact_run` per phase; the phase flagged on the ball signal (pong_013 REST) ringed and labelled with its session number | `diagnostics/motor_control.csv` | `folder_utc`, `phase`, `ball_impact_run`, `paddle_impact_run`, `ball_impact_run_flag` |
| d | `mobile_fraction` (= 1 - `immobile_fraction`) per phase, spread by campaign order, axis from 0; no marker | `diagnostics/motor_control.csv` | `folder_utc`, `phase`, `immobile_fraction` |
| e | `MBI_command` against `paddle_realized_move_index`, with the y = x line | `diagnostics/motor_control.csv` | `phase`, `MBI_command`, `paddle_realized_move_index` |
| f | Share of spikes on the motor electrodes over the sessions, per phase; the label counts the motor and measuring electrodes of a phase | `diagnostics/electrode_role_summary.csv`, `diagnostics/qc_session_note.csv` (session order), `diagnostics/electrode_role_rates.csv` (label) | `folder_utc`, `phase`, `motor_share`; `session_order`; `role` |

## Supplementary Fig. 3 - `rally_temporal_positions.png` (`fig_rally_temporal_positions`)

| panel | quantity | source | columns |
|---|---|---|---|
| a, b, c (G1, Rest, G2) | Rally `duration_s` (symlog axis from 0; grey band for the rallies with no hit (aces), whose duration is exactly 0) against `t_start_rel_s`, fixed-size points; T1 and T2 as shaded bands, named over the bands in a | `rally_durations.csv` | `phase`, `t_start_rel_s`, `duration_s` |

## Supplementary Tables

Supplementary Table 1 (sensitivities) is built from `results.csv` (rows
whose `analysis_set` is not `primary`). Supplementary Table 2 (launches
stopped by the run-time limit) is built from
`diagnostics/attempt_ledger.csv`, `diagnostics/time_limited_launches.csv`
and `diagnostics/motor_control.csv`.
