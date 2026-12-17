"""s03_qc - session-level quality control of the ball-impact position.

Reads manifest.parquet, game_events.parquet, long.csv and design.yaml,
appends the QC rows to long.csv and writes diagnostics/qc_session_note.csv
(columns in CODEBOOK.md). A session is noted when its longest run of HITs
at the same ball position is outlying (design.yaml `qc.ball_qc`). The note
is called `qc_session_note`. s03 excludes nothing: s05_stats builds the
session sets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

_PHASE_IDENTITY_COLUMNS = (
    "folder_utc",
    "measure_id",
    "phase",
    "phase_ordinal",
    "physical_execution_id",
)
"""The identity columns of a phase, as in s01_extract `_phase_table_identity`."""

_DEFAULT_DESIGN_YAML_PATH = Path(__file__).resolve().parent / "design.yaml"
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def same_position_runs(impacts: Sequence[float], tol: float) -> int:
    """The longest run of consecutive impacts within `tol` px of the run's
    first impact, not of the previous one. `impacts` are the positions of
    one signal at the HITs of a phase, in time order (s03: design.yaml
    `qc.ball_qc.position_field`; s07: `qc.descriptive_z.phase_flag.signals`),
    so a MISS does not break a run: the run is geometric, not a score. s03
    and s07 each have their own copy.
    """
    n = len(impacts)
    if n == 0:
        return 0
    best = 1
    for i in range(n):
        if n - i <= best:
            break  # no remaining start position can beat the current best
        anchor = impacts[i]
        j = i + 1
        while j < n and abs(impacts[j] - anchor) <= tol:
            j += 1
        best = max(best, j - i)
    return best


class MADZeroError(ValueError):
    """Raised by `zmad_flag` when MAD(x) == 0 (design.yaml
    `qc.ball_qc.mad_zero: stop_and_report`). Carries the session-level QC vector
    unchanged so that the caller can report it.
    """

    def __init__(self, x: Sequence[float]) -> None:
        self.x = list(x)
        super().__init__(
            "s03_qc.zmad_flag: MAD(x) == 0 - the QC fail-safe stops here and "
            f"reports the session-level QC vector as-is: {self.x!r}"
        )


def zmad_flag(
    x: Sequence[float],
    *,
    z_thr: float,
    constant: float,
    tukey_conjunction: bool,
    iqr_k: float,
) -> list[bool]:
    """qc_session_note: z = `constant` * (x - med(x)) / MAD(x), and a value is
    noted when |z| > `z_thr` and, with `tukey_conjunction`, x > Q3 + `iqr_k`
    IQR (design.yaml `qc.ball_qc.zmad`). Only the upper fence is used:
    `max_same_position_run` is a non-negative count, and only large values
    are anomalous. MAD == 0 raises `MADZeroError`, with the vector: z is
    undefined, and there is no epsilon and no fallback.
    """
    arr = np.asarray(x, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad == 0.0:
        raise MADZeroError(x)

    z = constant * (arr - med) / mad
    outlier_z = np.abs(z) > z_thr

    if tukey_conjunction:
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        outlier_tukey = arr > (q3 + iqr_k * iqr)
        flags = outlier_z & outlier_tukey
    else:
        flags = outlier_z

    return [bool(v) for v in flags]


@dataclass(frozen=True)
class QCTables:
    """Result of `assemble_qc_tables`: the QC rows to append to `long.csv`,
    and the session-level QC table that s05 reads to build the analysis
    sets.
    """

    qc_long: pd.DataFrame
    session_qc: pd.DataFrame
    qc_error: MADZeroError | None = None
    """Set when `zmad_flag` stops on MAD == 0: `qc_session_note` is then
    absent from `session_qc` and `qc_long`, and the caller reports the
    error."""


def assemble_qc_tables(
    game_events: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    position_field: str,
    tol_px: float,
    run_reset_on_miss: bool,
    z_thr: float,
    constant: float,
    tukey_conjunction: bool,
    iqr_k: float,
) -> QCTables:
    """The QC rows of long.csv and the session table of qc_session_note.csv,
    with no file I/O.

    Each phase gets two rows of window `full`: its `max_same_position_run`
    and the `qc_session_note` of its session, repeated on the three phases
    because long.csv is keyed by phase. The session table holds the maximum
    run over the three phases and `session_order`, read from `manifest`
    where s01 computes it. The loop runs over the phases of `manifest`, so
    a phase with no HIT gets a run of 0. On MAD == 0 the note is left out
    and `qc_error` is set. `run_reset_on_miss=True` raises
    NotImplementedError (design.yaml `qc.ball_qc.run_reset_on_miss`).
    """
    if run_reset_on_miss:
        raise NotImplementedError(
            "s03_qc.assemble_qc_tables: run_reset_on_miss=True has no defined "
            "behaviour; design.yaml qc.ball_qc.run_reset_on_miss is false, and "
            "no other reset rule is part of the design."
        )
    qc_long_rows: list[dict] = []
    per_phase_runs: dict[str, dict[str, int]] = {}

    game_events_by_key = {
        key: group
        for key, group in game_events.groupby(list(_PHASE_IDENTITY_COLUMNS), sort=False, dropna=False)
    }
    empty_game_events = game_events.iloc[0:0]
    expected_identities = manifest[list(_PHASE_IDENTITY_COLUMNS)].to_dict("records")

    for identity in expected_identities:
        key = tuple(identity[col] for col in _PHASE_IDENTITY_COLUMNS)
        group = game_events_by_key.get(key, empty_game_events)
        hits = group[group["kind"] == "HIT"].sort_values("timestamp_s")
        run = same_position_runs(hits[position_field].tolist(), tol_px)
        qc_long_rows.append(
            {**identity, "window": "full", "metric": "max_same_position_run", "value": float(run)}
        )
        per_phase_runs.setdefault(identity["folder_utc"], {})[identity["phase"]] = run

    folders = sorted(per_phase_runs)  # folder_utc sorts chronologically as a UTC timestamp string
    session_values = [max(per_phase_runs[folder].values()) for folder in folders]
    session_order_by_folder = manifest.drop_duplicates("folder_utc").set_index("folder_utc")["session_order"]
    session_qc = pd.DataFrame(
        {
            "folder_utc": folders,
            "session_order": [int(session_order_by_folder[f]) for f in folders],
            "max_same_position_run_session": session_values,
        }
    )

    try:
        session_qc["qc_session_note"] = zmad_flag(
            session_values, z_thr=z_thr, constant=constant, tukey_conjunction=tukey_conjunction, iqr_k=iqr_k
        )
    except MADZeroError as exc:
        # MAD == 0: no note. The run rows are kept: they need no decision.
        return QCTables(qc_long=pd.DataFrame(qc_long_rows), session_qc=session_qc, qc_error=exc)

    note_by_folder = dict(zip(session_qc["folder_utc"], session_qc["qc_session_note"]))
    for row in list(qc_long_rows):
        qc_long_rows.append(
            {
                **{k: row[k] for k in _PHASE_IDENTITY_COLUMNS},
                "window": "full",
                "metric": "qc_session_note",
                "value": float(note_by_folder[row["folder_utc"]]),
            }
        )

    return QCTables(qc_long=pd.DataFrame(qc_long_rows), session_qc=session_qc)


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
    """Run as `python cl1/s03_qc.py`, with no arguments, after s01_extract.py
    and s02_behaviour.py. Appends the QC rows to long.csv and writes
    diagnostics/qc_session_note.csv. Stops if long.csv already has QC rows,
    which a second run would write twice.
    """
    design = yaml.safe_load(_DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    ball_qc = design["qc"]["ball_qc"]

    game_events = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "game_events.parquet")
    manifest = pd.read_parquet(_DEFAULT_OUTPUT_DIR / "manifest.parquet")
    _assert_manifest_matches_running_code(manifest)
    _assert_config_sha256_matches_running_design(manifest)
    long_df = pd.read_csv(_DEFAULT_OUTPUT_DIR / "long.csv", float_precision="round_trip")
    if (long_df["metric"] == "max_same_position_run").any():
        raise RuntimeError(
            "s03_qc: long.csv already holds the QC rows of an earlier s03 run; "
            "start again from an empty cl1/output/ (run_pipeline.sh)."
        )

    print("Computing max_same_position_run / qc_session_note ...", flush=True)
    tables = assemble_qc_tables(
        game_events,
        manifest,
        position_field=ball_qc["position_field"],
        tol_px=ball_qc["tol_px"],
        run_reset_on_miss=ball_qc["run_reset_on_miss"],
        z_thr=ball_qc["zmad"]["z_thr"],
        constant=ball_qc["zmad"]["constant"],
        tukey_conjunction=ball_qc["zmad"]["tukey_conjunction"],
        iqr_k=ball_qc["zmad"]["iqr_k"],
    )

    diagnostics_dir = _DEFAULT_OUTPUT_DIR / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    if tables.qc_error is not None:
        print(str(tables.qc_error), flush=True)
        print(
            "qc_session_note blocked by the MAD==0 fail-safe. Writing "
            "max_same_position_run long.csv rows and the partial session_qc "
            "table only.",
            flush=True,
        )
        pd.concat([long_df, tables.qc_long], ignore_index=True).to_csv(
            _DEFAULT_OUTPUT_DIR / "long.csv", index=False, lineterminator="\n"
        )
        tables.session_qc.to_csv(diagnostics_dir / "qc_session_note.csv", index=False, lineterminator="\n")
        print(
            f"Wrote {len(tables.qc_long)} long.csv QC row(s) (max_same_position_run "
            f"only) and the partial session_qc table to {diagnostics_dir}.",
            flush=True,
        )
        return

    pd.concat([long_df, tables.qc_long], ignore_index=True).to_csv(
        _DEFAULT_OUTPUT_DIR / "long.csv", index=False, lineterminator="\n"
    )
    tables.session_qc.to_csv(diagnostics_dir / "qc_session_note.csv", index=False, lineterminator="\n")

    n_flagged = int(tables.session_qc["qc_session_note"].sum())
    n_sessions = len(tables.session_qc)
    print(
        f"QC: {n_flagged}/{n_sessions} session(s) noted (z_thr="
        f"{ball_qc['zmad']['z_thr']}). Wrote {len(tables.qc_long)} long.csv QC "
        f"row(s) and 1 diagnostics file to {diagnostics_dir}."
    )


if __name__ == "__main__":
    main()
