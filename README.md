# cl1-pong-longitudinal

Analysis pipeline for the CL1 Pong campaign (Cortical Labs CL1, chip 44255,
28 March to 4 May 2026): nine stage scripts that turn the `.h5` recordings of
the 26 analysis sessions into behavioural, neural and statistical results,
descriptive tables and figures.

In file and column names, *event* means a spike detected by the CL1
(multi-unit activity, no spike sorting) and *iei* means inter-spike interval.
The figures say spikes.

## Pipeline

| stage | script | writes (in `cl1/output/`) |
|---|---|---|
| s01 | `s01_extract.py` | `manifest.parquet`, `session_meta.json`, `events.parquet`, `stims.parquet`, `ticks.parquet`, `game_events.parquet`, `motor_regions.parquet`, `diagnostics/attempt_ledger.csv`, `diagnostics/registry_all.csv`; with `--time-limited-launches` and `--lock-characterisation`, the tables of the launches stopped by the run-time limit |
| s02 | `s02_behaviour.py` | `rally_durations.csv`, the behavioural rows of `long.csv` |
| s03 | `s03_qc.py` | the QC rows of `long.csv`, `diagnostics/qc_session_note.csv` |
| s04 | `s04_neural.py` | the neural rows of `long.csv` (network-burst rate and participation, Fano factor, mean spike rate, branching ratio), `diagnostics/neural_*.csv`, `diagnostics/observability.csv`, `diagnostics/electrode_role_*.csv` |
| s05 | `s05_stats.py` | `results.csv` (the 19 prespecified analyses and their sensitivities), `diagnostics/ci_diagnostics.csv`, `diagnostics/event_rate_descriptive.csv`, `diagnostics/behaviour_window_differences.csv` |
| s06 | `s06_figs.py` | `figures/` (six figures, PNG and PDF) |
| s07 | `s07_paddle_diagnostics.py` | `diagnostics/motor_control.csv` (descriptive) |
| s08 | `s08_discussion_descriptives.py` | `diagnostics/discussion_descriptives.csv`, `diagnostics/two_electrode_event_share.csv` (descriptive) |
| s09 | `s09_posthoc.py` | `posthoc/` (post-pulse detection profile and serve angles, descriptive) |

The stages take every threshold and parameter of the analysis from
`cl1/design.yaml` (see Campaign files). Its keys marked `[declared]` state a
rule in words and are not read by the code. The stages hand over through
the files in `cl1/output/` only, and none imports another. Every stage after
s01 refuses to run on a `manifest.parquet` written by a different code tree
(`analysis_code_hash`, the sha256 of the nine scripts) or from a different
`design.yaml` (`config_sha256`). s01 is the only stage that reads `.h5` files
and imports the Cortical Labs SDK. s07, s08 and s09 are descriptive: they
change no analysis set and never write `results.csv` or `long.csv`. Every
column is documented in [`cl1/CODEBOOK.md`](cl1/CODEBOOK.md), every figure
panel in [`cl1/FIGURE_PANEL_MAP.md`](cl1/FIGURE_PANEL_MAP.md).

## Requirements

- Python 3.12 with the pinned dependencies of
  [`requirements.txt`](requirements.txt) (`pip install -r requirements.txt`).
  The code is tested on Linux.
- The five campaign files of record 2, copied in place (see Campaign files).
- s01 only: the `.h5` recordings of the campaign (100 files: the 78 analysed
  and the 22 of the launches not analysed) and `cl-sdk` 1.0.0, the SDK of
  Cortical Labs, obtained separately (licensed CC BY-NC 4.0 and not
  redistributed here). The other stages need neither.
- s06 only: one of the fonts Arial, Helvetica or Liberation Sans
  (`fonts-liberation` on Debian and Ubuntu). s06 stops if none is
  installed.

The operating system, processor and memory of the run, and the run time of
each stage, are in `RUN_PROVENANCE.txt`, in record 2 (see Data).

## Campaign files

Five files describe the campaign. They are deposited with the outputs in
record 2 (see Data) and are not part of this package. Copy them in place
before running the stages or the tests:

| file | where | read by |
|---|---|---|
| `design.yaml` | `cl1/` | every stage: thresholds, parameters and the `corpus`, `cohort`, `discussion` and `posthoc` sections on the campaign |
| `qc_resolution.yaml` | `cl1/` | s05 and s06: primary and sensitivity session sets |
| `session_registry.csv` | repository root | s01: the 35 launches of the campaign |
| `device_run_history.csv` | repository root | s01 |
| `device_console_listing.csv` | repository root | s01 |

Git ignores them there. The CODEBOOK describes the three tables. These are
the files to adapt for other recordings of the same protocol. s08 and s09
take the sessions, phases and channels they describe from the `discussion`
and `posthoc` sections of `design.yaml`.

## Running the pipeline

The scripts are run from the repository root, in the order below. s01 runs
three times: with no option, with `--lock-characterisation` and, last, with
`--time-limited-launches`. The two runs with an option read the attempt
ledger written by the first. The other scripts take no arguments.
[`run_pipeline.sh`](run_pipeline.sh) runs the whole sequence from a clean
git checkout and writes `RUN_PROVENANCE.txt` and `pip_freeze.txt` in
`cl1/output/`.

```bash
python cl1/s01_extract.py
python cl1/s01_extract.py --lock-characterisation
python cl1/s02_behaviour.py
python cl1/s03_qc.py
python cl1/s04_neural.py
python cl1/s05_stats.py
python cl1/s07_paddle_diagnostics.py
python cl1/s08_discussion_descriptives.py
python cl1/s09_posthoc.py
python cl1/s06_figs.py
python cl1/s01_extract.py --time-limited-launches
```

s07 runs before s06 because the figures read `diagnostics/motor_control.csv`.
s03 and s04 append their rows to the `long.csv` written by s02 and stop if
those rows are already there, so a full run starts from an empty
`cl1/output/`.

For s01, copy [`cl1/paths.local.yaml.example`](cl1/paths.local.yaml.example)
to `cl1/paths.local.yaml` and set `h5_root` to the directory of the
recordings.

## Data

The release has two records:

- record 1 (https://doi.org/10.5281/zenodo.25187254), this package: the code and the tests.
- record 2 (https://doi.org/10.5281/zenodo.25187654), the output of a full run of this package (`run_pipeline.sh`):
  the s01 tables (`manifest.parquet`, `session_meta.json`, `events.parquet`,
  `stims.parquet`, `ticks.parquet`, `game_events.parquet`,
  `motor_regions.parquet`), `long.csv`, `results.csv`, `rally_durations.csv`,
  `diagnostics/`, `posthoc/`, the figures and the provenance of the run
  (`RUN_PROVENANCE.txt`, `pip_freeze.txt`), with the five campaign files,
  this repository's `cl1/CODEBOOK.md` and an inventory with the path, size
  and SHA-256 of every file.

The raw `.h5` recordings (100 files) are not deposited. They are available on
request. The SHA-256 digests of the 78 analysed files are in
`manifest.parquet` (`file_hash_sha256`).

## Reproducing the results from the deposit

Stages s02 to s09 can be rerun from the tables of record 2, without the
recordings or the SDK.

1. Create an environment with the Python version of the run
   (`RUN_PROVENANCE.txt` in record 2) and install the pinned dependencies with
   `pip install -r requirements.txt`. `pip_freeze.txt` in record 2 lists the
   whole environment of the run.
2. Unpack record 1. In it, copy the five campaign files of record 2 in place
   (see Campaign files) and create `cl1/output/` with the s01 outputs of
   record 2: `manifest.parquet`, `session_meta.json`, `events.parquet`,
   `stims.parquet`, `ticks.parquet`, `game_events.parquet`,
   `motor_regions.parquet` and, in `cl1/output/diagnostics/`,
   `attempt_ledger.csv`, `registry_all.csv`, `time_limited_launches.csv`,
   `time_limited_launches_long.csv`, `lock_characterisation.csv`.
3. Run, from the repository root:

   ```bash
   python cl1/s02_behaviour.py
   python cl1/s03_qc.py
   python cl1/s04_neural.py
   python cl1/s05_stats.py
   python cl1/s07_paddle_diagnostics.py
   python cl1/s08_discussion_descriptives.py
   python cl1/s09_posthoc.py
   python cl1/s06_figs.py
   ```

   The stages check that the manifest was written by this code and this
   `design.yaml`, and stop otherwise. On a system other than Linux, the
   branching fits (`branching_m`, `branching_tau`) and the estimates computed
   from them can differ in the last digits.

## Tests

```bash
pip install -r requirements.txt
python -m pytest cl1/tests -q
```

The tests run the functions of the stages on small synthetic inputs, on
the five campaign files and on some values computed from the recordings.
They need the campaign files in place (see Campaign files) but neither the
recordings nor the SDK, and take about 40 s on a two-core Linux machine.

## Structure

```
cl1-pong-longitudinal/
├── cl1/
│   ├── CODEBOOK.md                  # every input and output column
│   ├── FIGURE_PANEL_MAP.md          # every figure panel and its source columns
│   ├── paths.local.yaml.example     # copy to paths.local.yaml (s01 only)
│   ├── s01_extract.py ... s09_posthoc.py
│   └── tests/                       # pytest suite and fixtures
├── run_pipeline.sh                  # the full run, with its provenance
├── requirements.txt / pyproject.toml
├── CHANGELOG.md / CITATION.cff / LICENSE
└── README.md
```

## Citation and licence

Cite the software as in [`CITATION.cff`](CITATION.cff).

Copyright (c) 2026 Alma Mater Studiorum - Università di Bologna.

The code is released under the MIT licence ([LICENSE](LICENSE)). The files
of record 2, the campaign files among them, are released under the Creative
Commons Attribution 4.0 International licence (CC BY 4.0).

## Acknowledgements

The research leading to these results has received funding from Fondazione
CARISBO through the "Bando Ricerca scientifica e alta tecnologia 2025"
(project ID 22597_FIN; Principal Investigator: Stefano Diciotti) and from the
European Union - NextGenerationEU through the Italian Ministry of University
and Research under PNRR - M4C2-I1.3 Project PE_00000019 "HEAL ITALIA" to
Stefano Diciotti - CUP J33C22002920006. The views and opinions expressed are
those of the authors only and do not necessarily reflect those of the
European Union or the European Commission. Neither the European Union nor the
European Commission can be held responsible for them.
