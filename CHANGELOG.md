# Changelog

## [1.0.0] - 2026-12-17

First public release.

### What the package does

Nine stage scripts, run in the order given in README.md, turn the `.h5`
recordings of the CL1 Pong campaign (28 March to 4 May 2026, 35 launches,
30 session-days, 26 analysis sessions of three phases each: G1, REST, G2)
into:

- the extracted tables (s01): spikes, stimuli, gamestate ticks, game events,
  motor-region activity, the manifest with the SHA-256 of the 78 recordings,
  and the campaign tables (`registry_all.csv`, `attempt_ledger.csv`, the
  launches stopped by the run-time limit);
- the behavioural metrics (s02), the ball-position QC (s03) and the neural
  metrics (s04) of every phase, in `long.csv`;
- the 19 prespecified analyses and their sensitivities (s05, `results.csv`):
  exact Wilcoxon signed-rank tests with Pratt's zeros, Hodges-Lehmann
  estimates with intervals by inversion of the same test, Page's test;
- the figures (s06), the motor diagnostics (s07), the descriptive values of
  the campaign (s08) and the post hoc descriptive readings (s09: the
  detection profile after a stimulation pulse and the serve angles).

An undefined case stops the run or gives an NA. In `long.csv` an NA carries
its reason in `na_reason`, except for fano and branching_m.
