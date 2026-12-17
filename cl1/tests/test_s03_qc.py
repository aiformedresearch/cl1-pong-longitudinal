"""Unit tests of s03_qc: the zMAD rule, the MAD == 0 stop, the run of
same-position impacts and the QC tables.
"""

from __future__ import annotations

import pandas as pd
import pytest

from cl1.s03_qc import MADZeroError, assemble_qc_tables, zmad_flag

_Z_THR = 3.5
_CONSTANT = 0.6745
_IQR_K = 1.5


def test_zmad_flag_known_vector() -> None:
    """On a vector with a known single outlier, verify zmad_flag reproduces
    the expected flag set under z = 0.6745 * (x - med(x)) / MAD(x),
    outlier iff |z| > 3.5 and x > Q3 + 1.5*IQR (Tukey conjunction).

    x = [1, 2, 2, 3, 3, 3, 4, 4, 5, 50]: med = 3, MAD = 1, so
    z = 0.6745 * (x - 3); only x = 50 (z ~= 31.7) clears |z| > 3.5.
    Q1 = 2.25, Q3 = 4.0, IQR = 1.75, upper Tukey fence = 6.625; only
    x = 50 clears that too. Both conditions agree on a single outlier.
    """
    x = [1, 2, 2, 3, 3, 3, 4, 4, 5, 50]
    expected = [False] * 9 + [True]

    flags = zmad_flag(x, z_thr=_Z_THR, constant=_CONSTANT, tukey_conjunction=True, iqr_k=_IQR_K)

    assert flags == expected


def test_zmad_mad_zero_stops_and_reports() -> None:
    """On a vector with MAD == 0, verify the QC fail-safe: the routine
    stops (raises `MADZeroError`) and reports the session-level QC
    vector, with no implicit epsilon and no silent fallback.

    x = [5, 5, 5, 5, 9]: med = 5, deviations = [0, 0, 0, 0, 4], median
    of deviations = 0 -> MAD == 0.

    Also verify that the Tukey conjunction blocks a spurious flood of
    outliers when MAD is small but nonzero: a small MAD alone must not
    turn ordinary spread into outliers without also clearing the Tukey
    fence.

    x = [3]*11 + [4, 5, 6, 7, 8, 9, 10, 11, 12, 13] + [100]: med = 3.5,
    MAD = 0.5, so z = 0.6745 * (x - 3.5) / 0.5 clears |z| > 3.5 for
    every x in {7, ..., 13, 100} (7 "ordinary" values plus the real
    outlier), a flood if the z-rule were used alone. Q1 = 3.0,
    Q3 = 8.75, IQR = 5.75, upper Tukey fence = 17.375: only x = 100
    clears the fence, so the conjunction blocks the flood down to the
    single genuine outlier.
    """
    mad_zero_x = [5, 5, 5, 5, 9]
    with pytest.raises(MADZeroError) as exc_info:
        zmad_flag(mad_zero_x, z_thr=_Z_THR, constant=_CONSTANT, tukey_conjunction=True, iqr_k=_IQR_K)
    assert exc_info.value.x == mad_zero_x

    small_mad_x = [3] * 11 + [4, 5, 6, 7, 8, 9, 10, 11, 12, 13] + [100]
    expected = [False] * 21 + [True]

    flags = zmad_flag(small_mad_x, z_thr=_Z_THR, constant=_CONSTANT, tukey_conjunction=True, iqr_k=_IQR_K)

    assert flags == expected


def test_assemble_qc_tables_phase_with_zero_events_still_emits_row() -> None:
    """Every stage after s01 is driven by the 78 expected phases, not by the
    rows present in the table it reads, s03 included: a loop over
    `game_events.groupby(...)` would drop a phase with no HIT. Three
    phases in `manifest`, REST with no HIT/MISS rows in `game_events`."""
    g1 = {"folder_utc": "s1", "measure_id": "m1", "phase": "G1", "phase_ordinal": 0, "physical_execution_id": "e1"}
    rest = {"folder_utc": "s1", "measure_id": "m1", "phase": "REST", "phase_ordinal": 1, "physical_execution_id": "e1"}
    g2 = {"folder_utc": "s1", "measure_id": "m1", "phase": "G2", "phase_ordinal": 2, "physical_execution_id": "e1"}

    game_events = pd.DataFrame(
        [
            {**g1, "timestamp_s": 1.0, "kind": "HIT", "ball_y": 10.0},
            {**g1, "timestamp_s": 2.0, "kind": "HIT", "ball_y": 10.5},
            {**g2, "timestamp_s": 1.0, "kind": "HIT", "ball_y": 5.0},
        ]
    )
    manifest = pd.DataFrame(
        [
            {**g1, "session_order": 0},
            {**rest, "session_order": 0},
            {**g2, "session_order": 0},
        ]
    )

    tables = assemble_qc_tables(
        game_events,
        manifest,
        position_field="ball_y",
        tol_px=1.0,
        run_reset_on_miss=False,
        z_thr=_Z_THR,
        constant=_CONSTANT,
        tukey_conjunction=True,
        iqr_k=_IQR_K,
    )

    phases_in_qc_long = set(tables.qc_long["phase"])
    assert phases_in_qc_long == {"G1", "REST", "G2"}

    rest_row = tables.qc_long[
        (tables.qc_long["phase"] == "REST") & (tables.qc_long["metric"] == "max_same_position_run")
    ]
    assert len(rest_row) == 1
    assert rest_row["value"].iloc[0] == 0.0

    # session_qc must not lose the session either: max_over_phases still
    # resolves from the two non-empty phases (run=2 for G1, run=1 for G2).
    assert list(tables.session_qc["folder_utc"]) == ["s1"]
    assert tables.session_qc["max_same_position_run_session"].iloc[0] == 2.0


def test_main_refuses_a_long_csv_with_qc_rows(tmp_path, monkeypatch) -> None:
    """s03 appends to long.csv: a second run on the same output would write
    every QC row twice, so it stops."""
    import cl1.s03_qc as s03_qc

    out = tmp_path / "output"
    out.mkdir()
    for name in ("game_events", "manifest"):
        pd.DataFrame({"folder_utc": ["f"], "phase": ["G1"]}).to_parquet(out / f"{name}.parquet")
    pd.DataFrame({"metric": ["hit_miss", "max_same_position_run"], "value": [1.0, 2.0]}).to_csv(out / "long.csv", index=False)
    monkeypatch.setattr(s03_qc, "_DEFAULT_OUTPUT_DIR", out)
    monkeypatch.setattr(s03_qc, "_assert_manifest_matches_running_code", lambda manifest: None)
    monkeypatch.setattr(s03_qc, "_assert_config_sha256_matches_running_design", lambda manifest: None)
    with pytest.raises(RuntimeError, match="already holds the QC rows"):
        s03_qc.main()


def test_same_position_run_may_start_at_any_hit() -> None:
    """The run of 3 starts at the second HIT, inside the first run of 2."""
    from cl1.s03_qc import same_position_runs

    assert same_position_runs([3.5, 1.5, 1.0, 1.0], 2.0) == 3
