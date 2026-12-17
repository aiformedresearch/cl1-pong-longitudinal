# CODEBOOK

Column-by-column reference for the campaign tables of record 2 and
for every table the pipeline writes to `cl1/output/`. Column and file names
are those the pipeline writes; figures use display labels (`_DISPLAY` in
[`s06_figs.py`](s06_figs.py)), given here where they differ. The stages are
described in [`../README.md`](../README.md); the figure panels in
[`FIGURE_PANEL_MAP.md`](FIGURE_PANEL_MAP.md).

In file and column names, *event* means a spike detected by the CL1
(multi-unit activity, no spike sorting) and *iei* means inter-spike interval.

## Campaign tables (record 2)

### session_registry.csv

The session registry: one row per launch of the campaign, 28 March
(pong_001) to 4 May 2026, 35 rows (design.yaml `corpus.registry_rows`). It
lists the same 35 folders as `diagnostics/attempt_ledger.csv`.

| column | meaning |
|---|---|
| `folder_utc` | Recording folder of the launch (UTC start time, e.g. `2026-04-02_20-32-23.028+00-00`). |
| `measure_id` | Session label `pong_NNN` of the 26 analysis sessions; empty for the other launches. |
| `level` | `analysis`: one of the 26 sessions of the analysis set (26 rows). `not_analysed`: a launch between pong_001 and pong_026 that is not in the analysis set, because it ended by a recording error or was stopped by the run-time limit (8 rows). `extension`: the launch after the last analysis session (4 May, 17:59 UTC), same configuration, stopped by the run-time limit and not analysed (1 row). |
| `attempt_outcome` | The level, or `failed` for a hard timeout. No campaign row is `failed` (design.yaml `corpus.failed_runs: 0`): the two launches ended by a recording error (22 and 29 April) have `termination_cause` `recording_error_end_G1` in the ledger. |
| `note` | Free text: for the analysis sessions, where available, the match of the folder time with the G1 file; for the other launches, the device run history and the files on disk. No stage uses it to classify a launch. |

s01 stops if the header differs, a folder repeats, a level is not one of the
three, the counts disagree with design.yaml `corpus`, or a row lies outside
`corpus.campaign_dates_utc`. A recording folder dated outside the campaign is
left out and listed by s01 (`corpus.out_of_campaign_folders:
exclude_and_report`); a folder inside it must have a registry row.

### device_run_history.csv

The CL1 device application manager's run history, read on 2 September 2026.
It holds the 35 runs from 2 April (start of the console history) to 4 May
2026: the 32 Pong launches of the campaign and three runs of other
applications, which s01 leaves out. The three launches before 2 April
(pong_001-003) predate the console history. Columns: `start_cest`,
`end_cest`, `start_utc`, `end_utc` (minute precision), `duration` (`2h 16m`,
`45m`, `N/A`), `status` (`Completed`, `Failed`, `Timed out`, `Cancelled`),
`app`, `config`.

### device_console_listing.csv

The device console's view of the 9 campaign launches not analysed, read on 2
September 2026. s01 requires it, with no fallback, and stops unless it lists
exactly the registry folders whose level is not `analysis`.

| column | meaning |
|---|---|
| `folder_utc` | Folder name without the `+00-00` offset (s01 adds it back). |
| `console_status` / `console_duration` | Status and duration shown by the console. |
| `registry_level` / `registry_attempt_outcome` | The launch's `level` and `attempt_outcome` in the session registry. |
| `timeout_s` | Run-time limit of the launch's configuration (9,000 s; 10,800 s from 2 May). |
| `n_h5_on_device` | Number of `.h5` files the console listed for the folder: the source of the ledger's `n_h5_device`. |
| `phase_durations` | Phase kind, duration (min) and size (MB) of each file, as listed by the console. |

### design.yaml keys referred to below

- `neural.branching.readout_fitfunc: exponential_offset`: the fit from which
  s04 reads m, b and tau. The other two fits of `neural.branching.fitfuncs`
  serve the validity tests. s04 stops if the key names a fit with no m.
- `neural.channels.feedback_ids`: the feedback set, the 21 measuring
  electrodes of the three array columns that contain the sensory electrodes
  (electrodes 1-3, 5-6 and 8-23, without the ground and reference
  electrodes). It contains the 8 sensory electrodes and no motor electrode.
  Descriptive use only (s08).
- `qc.descriptive_z.phase_flag`: the per-phase flags of `motor_control.csv`.
- `posthoc`: the parameters of s09.

## Phase identity columns

Every per-phase table repeats these columns: `events.parquet`,
`stims.parquet`, `ticks.parquet`, `game_events.parquet`,
`motor_regions.parquet`, `long.csv`, `rally_durations.csv`,
`diagnostics/electrode_role_rates.csv`, `diagnostics/electrode_role_summary.csv`,
`diagnostics/motor_control.csv`, `diagnostics/neural_mr_coefficients.csv`,
`diagnostics/neural_mr_rk_curves.csv`, `diagnostics/neural_sensitivities.csv`.

| column | meaning |
|---|---|
| `folder_utc` | Recording folder of the session. |
| `measure_id` | Session label `pong_NNN`. |
| `phase` | `G1` \| `REST` \| `G2`. |
| `phase_ordinal` | The `.h5` file's `application["session_index"]` (0, 1, 2). |
| `physical_execution_id` | Identity of the game run that produced the phase (here the `folder_utc`, see `execution_identity_provenance`). |

## manifest.parquet

78 rows, one per analysis phase (26 sessions x 3 phases): the provenance
record that every stage after s01 reads and checks.

| column | meaning |
|---|---|
| phase identity columns | see above |
| `path` | The `.h5` file's path relative to the recordings root. |
| `file_hash_sha256` | sha256 of the `.h5` file. |
| `level` | `analysis` on every row (the other levels are in `diagnostics/registry_all.csv`). |
| `session_order` | 0..25, chronological rank of `folder_utc` among the 26 sessions (figures label it 1-26). |
| `retry_of` | Link to an earlier launch, when the recording declares one (empty in the campaign). |
| `execution_identity_provenance` | Where `physical_execution_id` comes from: `root_attrs`, `application`, or `registry_folder_utc` (the folder name, when the recording does not declare it; all 78 rows). |
| `recording_duration_s` | Duration of the recording (`attrs["duration_seconds"]`). |
| `phase_duration_s` | Last minus first gamestate tick. |
| `tail_s` | `phase_duration_s` minus the analysis window (2,700 s) when the phase is longer. |
| `final_game_state` / `final_event_kind` / `termination_coherent` | Last game state, last game event, and whether the phase ends with a MISS and POST_GAME (required of every analysis phase). |
| `div` | Days in vitro (design.yaml `cohort.div_anchor`: 18 November 2025 = DIV 32), on the calendar date of the laboratory's time zone (design.yaml `cohort.local_timezone`, Australia/Melbourne). |
| `days_since_medium_change` / `days_since_medium_change_provenance` | Days since the last Wednesday of the weekly medium-change series (`cohort.medium_change_rule`); `documented` when that change is confirmed (`cohort.medium_change_confirmed`), `scheduled` otherwise. |
| `detector_version` | The recorder's own `attrs["git_tag"]` (`beta-v0.30-4`), identical across the 78 files. |
| `analysis_code_hash` | sha256 of the bytes of the nine stage scripts `s0[1-9]_*.py`, sorted by name, line endings normalised to LF. Never a git commit, so it can be recomputed outside a checkout. Every stage after s01 refuses a manifest with another value. |
| `analysis_code_hash_source` | Always `content_sha256`. |
| `git_commit` | HEAD commit at run time, information only. |
| `config_sha256` | sha256 of the bytes of `design.yaml`; every stage after s01 refuses a manifest with another value. |
| `cl_sdk_version` | Installed `cl-sdk` version (1.0.0), the Cortical Labs SDK that reads the recordings. Not related to the version of this package. |

## session_meta.json

One entry per `.h5` file, keyed by its path relative to the recordings root:
the file's raw `attrs`, the outcome of the introspection checks (position
keys, electrode partition, execution identity, timestamp units), the
ground/reference silence check, the timestamp base found for each table
(`spikes`, `stims`, `gamestate_index`, `motor_regions`: relative or
absolute, and offset), the campaign constants (`paddle_height_px`,
`environment_size_px`, `motor_decoding`) and the file's declared
relative-timestamp flag. A nested JSON document for provenance, not a table.

The silence check finds no spike on the ground and reference electrodes in
the `spikes` table of each file. The SDK also checks the raw `samples`,
which the pipeline does not read: that check was run once, outside the
pipeline, on pong_016 G1 (`2026-04-19_09-41-39.659+00-00_44255_game.h5`,
sha256 `355d80891295bfca9d5ea343086e174d276ce4b2047f131e97c6db5028afe85a`,
67,824,967 frames). The ground electrodes 0, 7, 56 and 63 are non-zero on at
most 0.56% of the frames, against a limit of 10%, and the reference electrode
4 on 99.999%.

## events.parquet / stims.parquet

Phase identity columns plus `timestamp_s` and, in `events.parquet` only,
`channel` (the 59 measuring electrodes; ground and reference removed).
`stims.parquet` has one row per unique stimulation timestamp: a command that
stimulates several electrodes at once is one row. `timestamp_s` is on the
recording's absolute clock: each table's raw timestamps are classified as
relative or absolute on their own range and converted with their own offset,
so the two cases cannot be told apart in the written column. Event times lie
on the 25 kHz sample grid (40 µs).

## game_events.parquet

Phase identity columns plus `timestamp_s`, `kind` (`HIT`, `MISS`: transitions
into BALL_HIT_PADDLE and BALL_MISS, never ticks), `ball_y`, `paddle_y_raw`
(the paddle's lower edge, with +y up as in the game), `paddle_centre_y`
(`paddle_y_raw + 225/2`), `expected_hit_pos_y_px`.

## ticks.parquet

Phase identity columns plus `timestamp_s`, `game_state`, `ball_y`,
`paddle_y_raw`, `paddle_centre_y`, `paddle_y_vel_px_per_frame` (provenance
only, never used for a motor metric: design.yaml `motor.forbidden_source`),
`expected_hit_pos_y_px`. 100 ticks per second.

## motor_regions.parquet

Phase identity columns plus `timestamp_s`, the spike sums and means of the up
and down electrode regions (`*_region_spikes_sums`, `*_region_spikes_means`,
8 values each), the decoded command fields
`paddle_action_{down,up}_{value,gain,recovery,paddle_tracking,paddle_gain}`
and `paddle_action_max_gain`, `paddle_action_min_gain`.

## long.csv

One row per session x phase x window x metric. Phase identity columns plus:

| column | meaning |
|---|---|
| `window` | `full` = [0, 2700) s, `T1` = [0, 600) s, `T2` = [2100, 2700) s from the phase's first tick. |
| `metric` | `hit_miss`, `longest_rally`, `ace_ratio` (s02); `max_same_position_run`, `qc_session_note` (s03, window `full`, no `qc_session_note` row when MAD is 0, as in the campaign); `burst_rate`, `burst_participation`, `fano`, `event_rate`, `branching_m`, `branching_tau` (s04, window `full`). |
| `value` | The metric's value, raw (polarity is applied only in s05). |
| `n_rally` | Number of rallies in the window (behavioural metrics). |
| `na_reason` | Why a value is NA: `n_rally_0` (behaviour); `n_eligible_lt_spatial_min`, `IBeIth_not_estimable`, `B_eq_0` (burst metrics; `B_eq_0` makes burst_participation NA while burst_rate is 0); for `branching_tau`, `zero_variance_activity`, `fit_not_converged` or `tau_unresolved` (case `not_estimable`), `case_not_a` (tau is defined only in case A) or `m_hat_outside_unit_interval`. |
| `T_valid_s` | 2,700 s, the window that every estimator uses as its denominator. |
| `n_eligible` | Channels eligible for the network-burst estimator (of 59); burst metrics are NA below `round(0.20 x 59) = 12` (design.yaml `neural.burst_logIEI.network_burst.spatial_min_frac`). |
| `C_bar` / `n_bin` / `zero_bin_fraction` | For `fano`: mean pooled count per 1 s bin, number of bins, fraction of bins with no spike. |
| `case_table1` | For `branching_m` and `branching_tau`: validity case `A`, `B`, `C`, `D` (Wilting & Priesemann 2018, Supplementary Table 1) or `not_estimable`. |

| metric | figure label |
|---|---|
| `hit_miss` | Average rally length (hits per miss) |
| `longest_rally` | Longest rally (hits) |
| `ace_ratio` | Ace fraction (zero-hit rallies) |
| `fano` | Fano factor (population count, 1-s bins) |
| `branching_m` | Branching ratio m |
| `event_rate` | Mean spike rate per measuring electrode (Hz) |

The bins of s04 (`_bin_edges`) number `(t1 - t0) // bin_s` in floating point
over the 2,700 s window: 2,700 bins at 1 s and 10,800 at 250 ms, but 26,999
at 100 ms and 53,999 at 50 ms (`2700.0 // 0.1 == 26999.0`), so at those two
widths the last bin, although complete, is left out. This holds for all 78
phases; anyone rebuilding the counts must use the same grid.

## rally_durations.csv

One row per rally started in [0, 2700) s: phase identity columns plus
`length` (hits), `duration_s` (first HIT to closing MISS; 0 for an ace),
`t_start_rel_s` (start time from the phase's first tick). A rally that
starts in the tail is not written; a rally started before 2,700 s and closed
in the tail is written whole.

## results.csv

54 rows: the 19 prespecified analyses on the primary set, and the
sensitivity rows, each labelled by `analysis_set`.

| column | meaning |
|---|---|
| `analysis_id` | `family:metric:contrast`. |
| `analysis_set` | `primary`; `sens_excl_pong013` (the 19 analyses without pong_013, declared in `qc_resolution.yaml`); `two_sided` (the directional within-phase and difference-in-differences rows, two-sided); `fano_250ms`, `mr_100ms`, `spatial_5ch` (estimator variants); `masked` (stimulation mask). |
| `family` | `intrarun` (within-phase T2 - T1 of G1, G2, REST), `did` (difference in differences), `page` (Page's test), `neural`. |
| `metric` / `contrast` / `window` | The metric, the contrast (`G1`, `G2`, `REST`, `0.5*(dG1+dG2)-dREST`, `REST<G1<G2`, `0.5*(G1+G2)-REST`, `0.5*[(G1-R_mG1)+(G2-R_mG2)]`) and the window (`T2-T1` or `full`). |
| `n_expected` / `n_used` / `n_flagged_excluded` / `n_na_reasons` / `sensitivity_vacuous` | Sessions expected and used; sessions excluded by the set that had a value; NA reasons as `reason=count`; whether the set excludes sessions but none of them had a value. |
| `statistic_name` / `statistic_value` | `pratt_signed_rank_Tplus` (Wilcoxon signed-rank with Pratt's zeros) or `Page_L`. |
| `estimate_HL` / `ci95_lo` / `ci95_hi` | Hodges-Lehmann pseudomedian and 95% interval by inversion of the same exact test; ±Inf when a bound is not identified; NA for Page. |
| `alternative` | `greater` or `two-sided`. |
| `polarity` | Sign applied before testing (design.yaml `behaviour.polarity`: ace_ratio -1). |
| `mask_applied` | True only on `masked` rows. |
| `observable_fraction` | Fraction of time observable under the mask: the minimum over the four phases of the masked contrast and over the sessions that contribute to the row (1.0 when unmasked, empty when no session contributes). |
| `estimator_support` | Fraction of Fano bins used: below 1 only on the masked fano row; empty on the masked burst rows, which are censored by interval, not by bin. |
| `p_raw` | Exact p-value, uncorrected (`stats.multiplicity: none`). Always the last column. |

## diagnostics/ci_diagnostics.csv

One row per results.csv row, keyed like it: `n_used`, `n_nonzero`,
`ci_method` (`exact`, `not_applicable`, `page_no_ci`), `nominal_ci_level`,
`nearest_achievable_alpha`, `achieved_coverage`, and four columns on the
test-inversion grid of `hodges_lehmann_ci_scan`: `n_cells_evaluated`,
`n_cells_accepted`, `bound_from_open_interval_lo`, `bound_from_open_interval_hi`.

`nearest_achievable_alpha` is the largest two-sided p value below 0.05 that
the exact test can give on the observed differences, and `achieved_coverage`
is 1 - `nearest_achievable_alpha` (e.g. 0.9609 for n = 8 without ties). It
shows how discrete the test is at theta = 0. It is not the coverage of the
interval, since the zeros and ties of d - theta change with theta. The grid
has 2M+1 cells: the M Walsh averages, the open intervals between them and the
two outer rays. `bound_from_open_interval_lo` and `_hi` are True when the
bound comes from an accepted open interval, and the value is then the
adjacent node.

## diagnostics/registry_all.csv

The 35 registry rows: `folder_utc`, `measure_id`, `level`, `attempt_outcome`,
`note`, and `termination_cause` from `attempt_ledger.csv`.

## diagnostics/attempt_ledger.csv

One row per campaign launch (35), classified from `device_run_history.csv`
and the local `.h5` files rather than from the registry's `attempt_outcome`.

| column | meaning |
|---|---|
| `folder_utc` / `launch_utc` / `session_day_utc` / `measure_id` | Launch identity. |
| `level` | The registry level (`analysis`, `not_analysed`, `extension`). |
| `protocol_launch` | False for a launch of another configuration, whose run-history `config` lacks design.yaml `corpus.protocol_config_marker` (none in the campaign). |
| `console_status` / `console_duration_s` | From the run history; empty for pong_001-003, before the console history. |
| `timeout_s` | Run-time limit of the launch's configuration: 9,000 s, or 10,800 s from 2 May. |
| `n_h5_store` | `.h5` files in the local copy of the recordings. |
| `n_h5_device` | `.h5` files listed by the device console on 2 September 2026 (`device_console_listing.csv`); empty for the analysis sessions. |
| `phase_duration_s_G1/Rest/G2` / `tail_s_G1/Rest/G2` | Phase durations and tails beyond 2,700 s. |
| `killed_phase` | `session_index` of the phase stopped by the run-time limit (always G2's). |
| `session_day_outcome` | `completed` when a launch of the session-day is an analysis session, else `not_completed`; repeated on every launch of the day. |
| `termination_cause` | `completed_analysed` (26), `run_time_limit_G2_windows_complete` (4), `run_time_limit_G2_incomplete` (3), `recording_error_end_G1` (2). Two further causes, `completed_recordings_not_in_store` and `other_configuration_test`, do not occur in the campaign. |
| `termination_cause_source` | The evidence used, with the day the device records were read (design.yaml `corpus.device_records_read_utc`). |
| `relaunch_of` | The earlier launch of the same UTC day that did not complete, if any (5 relaunches: 35 launches, 30 session-days). |
| `note` | On the first launch of each session-day that shares its UTC date with another session-day: in the campaign, the two launches of 4 May. |

## diagnostics/qc_session_note.csv

One row per session (26): `folder_utc`, `session_order`,
`max_same_position_run_session` (the longest run of HIT impacts within 2 px
of the run's first impact, maximum over the three phases. Figure label
"Ball-impact run (hits)"). MAD is 0 on this vector, so the zMAD note
is undefined and the session sets come from `qc_resolution.yaml`.

## diagnostics/behaviour_window_differences.csv

234 rows (26 sessions x 3 phases x 3 metrics): `measure_id`, `phase`,
`metric`, `T1`, `T2`, `delta_raw` (T2 - T1), `delta_polarity` (polarity x
delta_raw).

## diagnostics/electrode_role_rates.csv / electrode_role_summary.csv

`electrode_role_rates.csv`: one row per phase and measuring electrode (78 x
59): phase identity columns, `channel`, `role` (`motor_up`, `motor_down`,
`sensory`, `unassigned`, from each file's electrode map), `known_silent`,
`n_events`, `T_valid_s`, `rate_hz`, `share_of_phase_total`.
`electrode_role_summary.csv`: one row per phase: `n_events_total`,
`motor_share` (figure label "Motor-electrode share of spikes (14 of 59)"),
`sensory_share`, `unassigned_share`, `array_wide_rate_hz`.

## diagnostics/event_rate_descriptive.csv

4 rows: per phase `n`, `median`, `iqr`, and a `contrast` row with the
Hodges-Lehmann `point_estimate` of `0.5*(G1+G2)-REST`, with no interval and
no p-value (event_rate is descriptive, not one of the 19 analyses).

## diagnostics/neural_mr_coefficients.csv / neural_mr_rk_curves.csv

`neural_mr_coefficients.csv`, one row per phase: `case_table1`,
`rejected_tests`, `m`, `b`, `tau`, `m_ts_epoch`, `m_sm_epoch` (figure
labels "m, trial-separated (9 epochs)", "m, stationary-mean (9 epochs)").
`neural_mr_rk_curves.csv`, one row per phase and lag `k` (1..40): `rk_full`,
`rk_full_fit_offset` (the fit read by design.yaml
`neural.branching.readout_fitfunc`), `rk_ts_epoch`, `rk_sm_epoch`.

`rejected_tests` lists, separated by `;`, the validity tests of Wilting &
Priesemann 2018 (Supplementary Note 5) that fire: `H_offset` (the fit with
offset is much better than the plain exponential), `H_tau` (the two fits'
tau differ by more than twice the smaller one), `H_lin` (a line fits better),
`H_rbar_le0` (the r_k are not above zero), `H_q1_eq0` (no trend in r_k). In the
campaign 32 phases are in case A, 45 in case B and 1 in case C. The test of the
positive offset (`H_offset`) rejects 45 of the 46 phases outside case A: all
those in case B (`H_offset` alone in 28, with `H_tau` in 16, with `H_lin` in
1); the one phase in case C has `H_rbar_le0` only.

`b` is `|A|` of the fit `|A|*exp(-k/tau) + O` (`popt[1]`, absolute value
since the sign of A is not identified by the model).

## diagnostics/neural_sensitivities.csv

One row per phase: `fano_250ms` with `fano_250ms_C_bar`, `fano_250ms_n_bin`,
`fano_250ms_zero_bin_fraction`; `branching_m_100ms`, `branching_tau_100ms`,
`branching_case_100ms`; `burst_rate_spatial5ch`,
`burst_participation_spatial5ch`, `burst_na_reason_spatial5ch`.

## diagnostics/neural_masked.csv / observability.csv

`neural_masked.csv`, one row per session (26): the masked contrasts
`burst_rate_masked`, `burst_participation_masked`, `fano_masked`
(`0.5*[(G1-R_mG1)+(G2-R_mG2)]`, with the inter-spike intervals and bins that
overlap the 2 ms after a stimulation pulse censored, design.yaml `mask`),
`observable_fraction_*`, and the censoring counts `n_iei_censored_*`,
`n_fano_bins_excluded_*`, `n_fano_bins_total_*` for G1, G2, REST_like_G1 and
REST_like_G2.
`observability.csv`, long format: `session_id`, `phase`, `mask_source`,
`estimator`, `bin_ms`, `observable_fraction` (time), `estimator_support`
(bins used over total), never averaged across REST's two masks.

## diagnostics/neural_logiei_distributions.csv

1,534 rows (26 sessions x 59 electrodes): `folder_utc`, `channel`, `IEIth_ms`
(logISI threshold calibrated on REST, `inf` when none), `void`, `eligible`.

## diagnostics/neural_network_burst_calibration.csv

One row per session, keyed by `measure_id`: `n_eligible`, `IBeIth_ms` (the
REST network-burst threshold, empty when not estimable), `void`, `na_reason`
(`too_few_channel_burst_onsets_in_rest`, `no_peaks_in_onset_histogram`,
`tallest_peak_is_last_no_later_peak`, `void_below_threshold`).

## diagnostics/motor_control.csv

78 rows (s07), descriptive only: it changes no analysis set.

| column | meaning (figure label) |
|---|---|
| `ball_impact_run` | Longest run of HIT impacts with `ball_y` within 2 px of the run's first impact ("Ball-impact run"). |
| `paddle_impact_run` | The same on `paddle_centre_y` ("Paddle-plateau"). |
| `n_episodes_k3` / `episodes_total_duration_s` | Non-overlapping same-position episodes of at least 3 impacts, and their total duration. |
| `endstop_fraction` / `endstop_which` | Fraction of HITs with the paddle at an end stop (0 or 225 px), and which (`0`, `225`, `both`, `none`) ("End-stop occupancy (fraction)"). |
| `immobile_max_run_s` / `immobile_fraction` | Longest stretch and fraction of time with `paddle_centre_y` exactly unchanged from tick to tick, counting runs of at least 3 ticks (`qc.long_dwell.min_episode_ticks`); figures show `1 - immobile_fraction` ("Mobile fraction of time"). |
| `paddle_realized_move_index` / `_na_reason` | (n_up - n_down) / (n_up + n_down) of the tick-to-tick paddle displacements in motor-active game states ("Realized-movement index"). |
| `n_up_realized` / `n_down_realized` / `n_zero_realized` / `n_excluded_non_motor_realized` / `n_deltas_realized` | The counts behind it. |
| `ball_impact_run_z` / `paddle_impact_run_z` / `immobile_max_run_z` and `*_z_scale` | Descriptive Iglewicz-Hoaglin z on the 26 session maxima, with the standardisation used (`MAD`, or `MeanAD` when MAD is 0). |
| `ball_impact_run_flag` / `paddle_impact_run_flag` | Per-phase flag (design.yaml `qc.descriptive_z.phase_flag`): over the 78 phase values of the signal, \|z\| > 3.5 with z = 0.6745 (x - median) / MAD, or (x - median) / (1.2533 MeanAD) when MAD is 0, and x above the upper Tukey fence Q3 + 1.5 IQR. A flag marks that phase and that signal only; it never propagates and excludes nothing. Supplementary Fig. 2 draws it over its point. |
| `ball_impact_run_flag_scale` / `paddle_impact_run_flag_scale` | Standardisation of the flag's z: `MeanAD` for the ball (median 2, MAD 0, MeanAD 0.68: threshold 2 + 3.5 x 1.2533 x 0.68 = 4.98, Tukey fence 3.5), `MAD` for the paddle (median 7, MAD 4: threshold 7 + 3.5 x 4 / 0.6745 = 27.76, Tukey fence 22.6). In the campaign the flags mark pong_013 REST (ball, 21) and pong_016 G1, pong_020 G1, REST and G2, pong_023 REST (paddle). |
| `MBI_command` / `_na_reason` | (n_up - n_down) / (n_up + n_down) of the decoded command in motor-active game states, +1 all up, -1 all down ("Motor-bias index, command"); +y is up in the game and in the recorded coordinates. |
| `n_up` / `n_down` / `n_null` / `n_ticks` | The counts behind it. |

## diagnostics/time_limited_launches.csv / time_limited_launches_long.csv

The 7 launches stopped by the run-time limit, outside the analysis set: the
rows of attempt_ledger.csv whose `termination_cause` is `run_time_limit_*`
(`python cl1/s01_extract.py --time-limited-launches`). With no such launch in
the ledger, this table, its long table and lock_characterisation.csv have
their header and no row.

`time_limited_launches.csv`, 21 rows (7 launches x 3 phases): `folder_utc`,
`phase`, `session_index`, `readable_status` (`readable`, `truncated`,
`unreadable`; never repaired), `read_error`, `duration_s`, `n_hit`, `n_miss`,
`n_miss_after_2700s`, `t_last_miss_rel_s`, `open_rally_duration_s`,
`open_rally_n_hits` (the rally under way when the file ends),
`stereotypy_window`, `stereotypy_na_reason`, and within that window
`paddle_immobile_fraction`, `paddle_immobile_max_run_s` (runs of at least 3
ticks, as in s07), `ball_impact_max_run`, `endstop_fraction`, `endstop_which`.
`stereotypy_window` is `final_open_rally` for the stopped G2 (its last
rally), `tail_gt_600s` for a G1 or REST phase whose tail is longer than
600 s (design.yaml `windows.long_tail_s`), with the whole tail beyond
2,700 s as the window, and otherwise `not_applicable`.

`time_limited_launches_long.csv`: for the 4 launches whose three phases all
cover 2,700 s, the behavioural rows of long.csv (`hit_miss`,
`longest_rally`, `ace_ratio` x `full`, `T1`, `T2`), never added to long.csv.
Its identity columns are `folder_utc`, `phase` and `phase_ordinal`.

## diagnostics/lock_characterisation.csv

The launches stopped by the run-time limit on the session-days not completed
(attempt_ledger.csv): 5 launches of 4 session-days (30 April; 1 May twice; 2
May; 4 May after pong_026), 15 rows (`python cl1/s01_extract.py
--lock-characterisation`). The columns describe four conditions of a rally
still open when the run-time limit stopped the launch:

- `tick_coverage` and `max_tick_gap_s`: the gamestate runs to the end.
- `last_event_is_miss`, `t_last_miss_s`, `terminal_exchange_s`: the phase
  does not end on a MISS.
- `terminal_paddle_y_n_unique`: the number of distinct paddle positions
  (`paddle_centre_y`) at the HITs after the last MISS. A value of 1 is one
  position at those HITs, not a paddle that never moved between them.
- `run_end_minus_timeout_s`: the three phase durations minus `timeout_s`,
  one value per launch.

`na_reason` says why the columns anchored on the last MISS are empty
(`unreadable`, `truncated`, `no_miss_in_phase`, `no_game_events_in_phase`).

## diagnostics/discussion_descriptives.csv

Descriptive values of the campaign (s08): `name` (unique), `value`, `n` (the
number of sessions, phases or intervals behind the value), `source_file`,
`definition` (what the value is, in one sentence). Counts, medians, means,
sums, shares, minima, maxima and Hodges-Lehmann point estimates: no test, no
interval. The session groups, channels and bounds are in design.yaml
`discussion`, and the names of the groups are part of `name`. The families
of `name`:

- `sign_count_{metric}_{phase}_{positive|negative|zero}`, `hl_*`, `median_full_*`,
  `motor_share_*`, `*_abs_mbi_command_*`, `*_immobile_max_run_s_*`,
  `n_sessions_*_all_phases_exceed_*_max`,
  `*_endstop_fraction_20_24`: signs of the window differences, paired
  Hodges-Lehmann contrasts, medians on the full window, motor-electrode share
  per session, and motor summaries over the session groups of design.yaml
  `discussion.motor_sessions` (first 19, last 7, 20-24);
- `median_full_fano_1s_*`, `median_mobile_fraction_all_phases`: median Fano
  factor at 1 s per phase, and median of `1 - immobile_fraction` over the 78
  phases;
- `page_longest_rally_*`, `ordering_rest_le_g1_le_g2_*`: each session's
  contribution `L_s - 12` to Page's L for the longest rally, summed by group,
  and the sessions where Rest <= G1 <= G2;
- `g2_long_rally_*`: motor summaries of the G2 phases with the longest
  rallies;
- `rest_share_*`, `two_electrode_*`, `share_*`, `feedback_*`: the share of
  spikes on named electrode pairs in REST, the share of the two most active
  electrodes of each phase, the most frequent pair by session group, and the
  rates of the feedback set (`neural.channels.feedback_ids`);
- `phases_ending_exactly_2700s`, `phase_span_min_s`: phases whose recorded
  duration (last minus first tick) is 2,700 s within 0.05 s (design.yaml
  `discussion.exact_end_tolerance_s`), and the shortest recorded duration;
- `rest_min_iei_*`, `game_short_iei_*`, `game_iei_below_rest_min_*`: short
  intervals between spikes of one electrode in the Game phases, counted on the
  sample grid (`round(Δt x 25000)`, 3.8 ms = 95 samples), on the analysis
  window and, with the suffix `_whole_phase`, on the whole recording.

## diagnostics/two_electrode_event_share.csv

One row per phase (78): `folder_utc`, `measure_id`, `phase`, `electrodes`
(the two electrodes with most spikes, ties to the lower number, as `a;b`),
`n_events` (the spikes of the phase), `event_share` (the share of them on the
two electrodes), in the analysis window, from `electrode_role_rates.csv`.

## posthoc/ (s09)

Descriptive readings after the 19 analyses (design.yaml `posthoc`): counts
and point estimates only, no test and no interval. The values tables
(`*_values.csv`) have the columns of `discussion_descriptives.csv`.

`post_pulse_profile.csv` (500 rows): `delay_ms_from`, `delay_ms_to` (0.5 ms
bins of the time since the last stimulation pulse, to 250 ms),
`relative_rate_median` (median over the 52 Game phases of the spikes in the
bin per unit of time the phase spent at that delay, relative to the same
quantity 20-30 ms after the pulse).
`post_pulse_by_phase.csv` (52 rows): `folder_utc`, `measure_id`, `phase`,
`events`, `events_within_5ms`, `first_delay_samples`, `edge_ratio`,
`edge_present`. `post_pulse_values.csv`: `events_within_5ms_after_pulse`
(0), `first_delay_samples_min`/`_max` (135, 140), `recovery_edge_sample`
(262), `recovery_edge_ms` (10.48), `recovery_edge_phases` (52),
`recovery_edge_ratio_median`, `relative_rate_*`.

`recovery_edge` is an operational edge of the recorded count: the first delay
(samples, pooled over the Game phases) after which the recorded rate returns
to its level between pulses. It has no physiological meaning: the profile
does not say how many spikes are lost, and does not separate a suppression of
the recording from a response of the culture.

`serve_angles_by_rally.csv` (one row per rally): `measure_id`,
`session_number`, `phase`, `rally_index`, `is_first_serve`, `t_start_rel_s`,
`in_window` (the rally started in [0, 2700) s and is a row of
rally_durations.csv), `t_miss_s`, `hits`, `vy_px_per_tick` (median of the
non-zero |Δ ball_y| between consecutive ticks in a window before the MISS,
design.yaml `posthoc.serve_angles`; empty when the window has too few
ticks), `theta_deg` (`arctan(|vy| / 0.9)`), `dtheta_deg` (`theta_deg`
minus 32.55°, the angle at which the ball returns to the height it left),
`drift_px_per_return`, `in_band` (within 0.51° of 32.55°).
`serve_angles_rallies_30plus.csv`: `measure_id`, `phase`, `hits` and
`theta_deg` of the rallies of 30 hits or more that started in the analysis
window.
`serve_angles_values.csv`: the summary values; rows `whole_phase_*` include
the rallies started in the tail.

## figures/

The six figures (s06), each as PNG (300 dpi, at least 2,126 px wide) and
vector PDF: `campaign_and_qc` (Fig. 2), `behavioural_contrasts` (Fig. 3),
`event_stream_contrasts` (Fig. 4), `mr_diagnostics` (Supplementary Fig. 1),
`stereotypy_and_motor` (Supplementary Fig. 2), `rally_temporal_positions`
(Supplementary Fig. 3). Supplementary Table 1 is built from results.csv and
Supplementary Table 2 from `attempt_ledger.csv`, `time_limited_launches.csv`
and `motor_control.csv`.

## RUN_PROVENANCE.txt / pip_freeze.txt

Written in `cl1/output/` by `run_pipeline.sh`: the tag, commit, code and
configuration hashes of the run, its machine (operating system, processor,
memory), the dependency versions and the run time of each command, and the
full `pip freeze` of its environment.

---

*The code of the stages and [`design.yaml`](design.yaml) are the reference.*
