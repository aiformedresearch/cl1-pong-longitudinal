"""Unit tests of build_manifest and the helpers it uses: the session
registry, the cohort dates, the code and configuration identity, the
manifest, the attempt ledger and the output files.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cl1.s01_extract import (
    DeviceRunHistoryRow,
    GamestateTick,
    ManifestRow,
    RawEventTable,
    TableTimestampBase,
    TimestampBase,
    RegistryRow,
    build_manifest,
    write_outputs,
)
from cl1.s01_extract import (
    _build_attempt_ledger,
    _build_gamestate_ticks,
    _build_motor_regions_ticks,
    _check_termination_coherence,
    _compute_analysis_code_hash,
    _current_git_commit,
    _coerce_date,
    _compute_days_since_medium_change,
    _compute_div,
    _extract_config_for_identity,
    _extract_max_game_time_and_timeout_s,
    _folder_utc_from_path,
    _folder_utc_minute_key,
    _group_paths_by_folder,
    _hash_file,
    _json_normalize,
    _assert_all_identical,
    _last_scheduled_wednesday,
    _local_date,
    _parse_console_duration_s,
    _parse_medium_change_rule,
    _read_device_run_history,
    _read_n_h5_device,
    _read_registry,
    _validate_registry,
)
import cl1.s01_extract as s01_extract


_REAL_REGISTRY = s01_extract._DEFAULT_REGISTRY_PATH


_MEASURING_IDS = sorted(set(range(64)) - {0, 4, 7, 56, 63})


def _expected_channels() -> dict:
    # As design.yaml neural.channels: explicit index lists, never counts.
    return {
        "measuring_ids": list(_MEASURING_IDS),
        "reference_channels": [4],
        "ground_channels": [0, 7, 56, 63],
    }


def _corpus_spec(**overrides) -> dict:
    # failed_runs is 0, as in design.yaml; the tests about failed rows pass
    # their own value. The assay session and the configuration marker are
    # those of design.yaml.
    spec = {
        "sessions": 26, "files": 78, "failed_runs": 0,
        "assay_session": "pong_001", "protocol_config_marker": "BYCN",
        "device_records_read_utc": "2026-09-02",
    }
    spec.update(overrides)
    return spec


def _cohort_kwargs(**overrides) -> dict:
    kwargs = {
        "div_anchor": {"date": "2025-11-18", "div": 32},
        "medium_change_rule": "weekly_wednesday_from_2026-03-04",
        "medium_change_confirmed": ["2026-03-25", "2026-04-08", "2026-04-15"],
        "local_timezone": "Australia/Melbourne",
    }
    kwargs.update(overrides)
    return kwargs


def _code_hash_kwargs(**overrides) -> dict:
    # Fixed stand-ins: these tests check only that the values are written
    # unchanged on every manifest row, not the hashes themselves.
    kwargs = {
        "analysis_code_hash": "test-analysis-code-hash",
        "analysis_code_hash_source": "content_sha256",
        "git_commit": "test-git-commit",
        "config_sha256": "test-config-sha256",
        "cl_sdk_version": "test-cl-sdk-version",
    }
    kwargs.update(overrides)
    return kwargs


def _ledger_kwargs(tmp_path: Path, **overrides) -> dict:
    # The attempt ledger needs h5_root (the files of the launches outside the
    # analysis set), the run history (how each launch ended), the analysis
    # window (G2 completeness) and the console's file counts. Most fixtures
    # have only analysis rows, so empty values are enough; the tests with
    # other rows pass matching values.
    kwargs = {
        "h5_root": tmp_path,
        "device_run_history_rows": [],
        "analysis_window_s": 2700.0,
        "n_h5_device_by_folder": {},
    }
    kwargs.update(overrides)
    return kwargs


def _row(folder: str, level: str | None = "analysis", outcome: str | None = None, *, measure_id=None, note=None) -> RegistryRow:
    """A registry row; the attempt outcome repeats the level unless given."""
    return RegistryRow(folder, measure_id, level, level if outcome is None else outcome, note)


# session registry: parsing and validation


_REGISTRY_HEADER = "folder_utc,measure_id,level,attempt_outcome,note"


def _write_registry(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "session_registry.csv"
    path.write_text("\n".join([_REGISTRY_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def test_read_registry_parses_and_cleans_blanks(tmp_path: Path) -> None:
    path = _write_registry(
        tmp_path,
        [
            "folder_a,pong_001,analysis,analysis,some note",
            "folder_b,,,,",  # every optional field blank
        ],
    )
    rows = _read_registry(path)
    assert rows == [
        RegistryRow(
            folder_utc="folder_a",
            measure_id="pong_001",
            level="analysis",
            attempt_outcome="analysis",
            note="some note",
        ),
        RegistryRow(
            folder_utc="folder_b",
            measure_id=None,
            level=None,
            attempt_outcome=None,
            note=None,
        ),
    ]


def test_read_registry_bad_header_raises(tmp_path: Path) -> None:
    path = tmp_path / "session_registry.csv"
    path.write_text("folder_utc,level\nfolder_a,analysis\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        _read_registry(path)


def test_read_registry_duplicate_folder_raises(tmp_path: Path) -> None:
    path = _write_registry(
        tmp_path,
        [
            "folder_a,pong_001,analysis,analysis,",
            "folder_a,pong_002,analysis,analysis,",
        ],
    )
    with pytest.raises(ValueError, match="duplicate folder_utc"):
        _read_registry(path)


def test_validate_registry_invalid_level_raises() -> None:
    rows = [_row("f1", "NOT_A_REAL_LEVEL", None)]
    with pytest.raises(ValueError, match="level outside"):
        _validate_registry(rows, corpus_spec=_corpus_spec())


def test_validate_registry_wrong_analysis_count_raises() -> None:
    rows = [_row(f"f{i}", "analysis", None) for i in range(3)]
    with pytest.raises(ValueError, match="analysis rows"):
        _validate_registry(rows, corpus_spec=_corpus_spec(sessions=26))


def test_validate_registry_warns_on_unresolved() -> None:
    rows = [_row(f"a{i}") for i in range(26)] + [_row("unresolved1", None, None, note="candidate")]
    warnings = _validate_registry(rows, corpus_spec=_corpus_spec())
    assert "1 registry row(s) have a blank level" in " ".join(warnings)


def test_validate_registry_rejects_out_of_campaign_levels() -> None:
    """The registry covers the campaign only, so a pre-campaign or
    post-campaign level is not a legal value."""
    for level in ("pre_campaign", "post_campaign"):
        rows = [_row(f"a{i}") for i in range(26)]
        rows.append(_row("x", level))
        with pytest.raises(ValueError, match="level outside"):
            _validate_registry(rows, corpus_spec=_corpus_spec())


def test_validate_registry_invalid_attempt_outcome_raises() -> None:
    rows = [_row(f"a{i}") for i in range(26)] + [_row("r1", "not_analysed", "NOT_A_REAL_OUTCOME")]
    with pytest.raises(ValueError, match="attempt_outcome. value outside"):
        _validate_registry(rows, corpus_spec=_corpus_spec())


def test_validate_registry_n_failed_mismatch_is_blocking_not_a_warning() -> None:
    """A number of failed rows different from corpus.failed_runs stops the
    run; it is never a warning."""
    rows = [_row(f"a{i}") for i in range(26)] + [_row("r1", "not_analysed")]  # 0 failed, not 4
    with pytest.raises(ValueError, match="failed.*failed_runs"):
        _validate_registry(rows, corpus_spec=_corpus_spec(failed_runs=4))


def test_validate_registry_n_failed_matching_passes() -> None:
    rows = [_row(f"a{i}") for i in range(26)] + [_row(f"r{i}", "not_analysed", "failed") for i in range(4)]
    warnings = _validate_registry(rows, corpus_spec=_corpus_spec(failed_runs=4))
    assert isinstance(warnings, list)  # did not raise


def test_real_registry_has_the_campaign_composition() -> None:
    """The released registry: 26 analysis + 8 not_analysed + 1 extension =
    35 rows, none unresolved, none failed (design.yaml `corpus`)."""
    design = yaml.safe_load((Path(s01_extract.__file__).parent / "design.yaml").read_text(encoding="utf-8"))
    rows = _read_registry(_REAL_REGISTRY)
    warnings = _validate_registry(rows, corpus_spec=design["corpus"])
    assert warnings == []
    counts = {level: sum(1 for r in rows if r.level == level) for level in ("analysis", "not_analysed", "extension")}
    assert counts == {"analysis": 26, "not_analysed": 8, "extension": 1}
    assert len(rows) == design["corpus"]["registry_rows"] == 35
    assert sum(1 for r in rows if r.attempt_outcome == "failed") == design["corpus"]["failed_runs"] == 0


def test_real_registry_lies_within_the_campaign() -> None:
    design = yaml.safe_load((Path(s01_extract.__file__).parent / "design.yaml").read_text(encoding="utf-8"))
    rows = _read_registry(_REAL_REGISTRY)
    s01_extract._assert_registry_within_campaign(rows, corpus_spec=design["corpus"])
    assert min(r.folder_utc for r in rows)[:10] == design["corpus"]["campaign_dates_utc"][0]
    assert max(r.folder_utc for r in rows)[:10] == design["corpus"]["campaign_dates_utc"][1]


def test_assert_registry_within_campaign_raises_outside() -> None:
    spec = {"campaign_dates_utc": ["2026-03-28", "2026-05-04"]}
    rows = [_row("2026-05-05_15-49-42.515+00-00", "not_analysed")]
    with pytest.raises(ValueError, match="outside the campaign"):
        s01_extract._assert_registry_within_campaign(rows, corpus_spec=spec)


def test_split_paths_by_campaign_excludes_and_reports() -> None:
    spec = {"campaign_dates_utc": ["2026-03-28", "2026-05-04"], "out_of_campaign_folders": "exclude_and_report"}
    paths = [
        Path("/root/2026-03-27_17-50-50.247+00-00/a.h5"),
        Path("/root/2026-03-28_17-46-32.946+00-00/a.h5"),
        Path("/root/2026-05-04_17-59-37.103+00-00/a.h5"),
        Path("/root/2026-05-05_15-49-42.515+00-00/a.h5"),
        Path("/root/2026-05-05_15-49-42.515+00-00/b.h5"),
    ]
    kept, excluded = s01_extract._split_paths_by_campaign(paths, corpus_spec=spec)
    assert kept == paths[1:3]
    assert excluded == ["2026-03-27_17-50-50.247+00-00", "2026-05-05_15-49-42.515+00-00"]


def test_split_paths_by_campaign_unknown_rule_raises() -> None:
    spec = {"campaign_dates_utc": ["2026-03-28", "2026-05-04"], "out_of_campaign_folders": "ignore"}
    with pytest.raises(ValueError, match="unknown rule"):
        s01_extract._split_paths_by_campaign([], corpus_spec=spec)


def test_device_run_history_covers_the_campaign_console_period_only() -> None:
    """The released device history holds the console runs from 2 April
    (start of the console history) to 4 May: 32 campaign Pong launches
    and three non-Pong runs of 8-9 April."""
    rows = _read_device_run_history(s01_extract._DEFAULT_DEVICE_RUN_HISTORY_PATH)
    assert len(rows) == 35
    assert min(r.start_utc for r in rows)[:10] == "2026-04-02"
    assert max(r.start_utc for r in rows)[:10] == "2026-05-04"
    assert sum(1 for r in rows if r.app == "Pong") == 32
    assert sorted(r.start_utc[:10] for r in rows if r.app != "Pong") == ["2026-04-08", "2026-04-08", "2026-04-09"]


def test_console_listing_lists_the_launches_not_analysed() -> None:
    """The released console table lists exactly the 9 campaign launches
    outside the analysis set, and s01 stops when it does not."""
    rows = _read_registry(_REAL_REGISTRY)
    counts = _read_n_h5_device(s01_extract._DEFAULT_DEVICE_CONSOLE_LISTING_PATH)
    assert len(counts) == 9
    s01_extract._assert_console_listing_covers_registry(counts, rows)
    with pytest.raises(ValueError, match="missing"):
        s01_extract._assert_console_listing_covers_registry(dict(list(counts.items())[1:]), rows)


# path/folder helpers, hashing


def test_folder_utc_from_path() -> None:
    path = Path("/data/cl-pong/00000/2026-04-02_20-32-23.028+00-00/ts_00000_game.h5")
    assert _folder_utc_from_path(path) == "2026-04-02_20-32-23.028+00-00"


def test_group_paths_by_folder() -> None:
    a1 = Path("/x/folder_a/g1.h5")
    a2 = Path("/x/folder_a/g2.h5")
    b1 = Path("/x/folder_b/g1.h5")
    grouped = _group_paths_by_folder([a1, a2, b1])
    assert grouped == {"folder_a": [a1, a2], "folder_b": [b1]}


def test_hash_file_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "sample.bin"
    content = b"some bytes" * 100_000  # exercise the chunked read loop
    path.write_bytes(content)
    assert _hash_file(path) == hashlib.sha256(content).hexdigest()


# analysis_code_hash


def _init_git_repo(repo_root: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=repo_root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_root, check=True)


def test_compute_analysis_code_hash_is_content_sha256_lf_normalized(tmp_path: Path) -> None:
    """The content sha256 of `script_paths`, sorted by name whatever the
    call order, with CRLF read as LF."""
    script_a = tmp_path / "s01_extract.py"
    script_a.write_bytes(b"# v1\r\n")  # CRLF on disk
    script_b = tmp_path / "s02_behaviour.py"
    script_b.write_bytes(b"# v2\n")

    code_hash, source = _compute_analysis_code_hash(script_paths=[script_b, script_a])  # unsorted call order

    expected_digest = hashlib.sha256()
    for path in sorted([script_a, script_b]):
        expected_digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    assert source == "content_sha256"
    assert code_hash == expected_digest.hexdigest()


def test_compute_analysis_code_hash_unaffected_by_git_commit(tmp_path: Path) -> None:
    """A committed working tree still gives the content hash of
    `script_paths`: the state of git never changes the identity, which
    would otherwise fail outside a checkout (an unpacked archive)."""
    _init_git_repo(tmp_path)
    script = tmp_path / "s01_extract.py"
    script.write_bytes(b"# v1\n")  # LF on every platform, as the hash expects
    import subprocess

    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)

    code_hash, source = _compute_analysis_code_hash(script_paths=[script])

    assert source == "content_sha256"
    assert code_hash == hashlib.sha256(script.read_bytes()).hexdigest()


def test_current_git_commit_returns_head_in_a_git_checkout(tmp_path: Path) -> None:
    """`git_commit` is information only: filled whenever HEAD resolves,
    whether or not the working tree is clean."""
    import subprocess

    _init_git_repo(tmp_path)
    (tmp_path / "s01_extract.py").write_text("# v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
    (tmp_path / "s01_extract.py").write_text("# uncommitted edit\n", encoding="utf-8")  # dirties the tree

    expected = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert _current_git_commit(repo_root=tmp_path) == expected


def test_current_git_commit_none_outside_a_git_checkout(tmp_path: Path) -> None:
    assert _current_git_commit(repo_root=tmp_path) is None


# config identity / generic identical-across-files assert


def test_extract_config_for_identity_excludes_variable_keys() -> None:
    attrs = {
        "application": {
            "session_index": 1,
            "physical_execution_id": "exec-1",
            "retry_of": None,
            "max_game_time_s": 2700,
        }
    }
    assert _extract_config_for_identity(attrs) == {"max_game_time_s": 2700}


def test_assert_all_identical_matching() -> None:
    assert _assert_all_identical(["x", "x", "x"], label="test") == "x"


def test_assert_all_identical_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="not identical"):
        _assert_all_identical(["x", "y"], label="test")


def test_json_normalize_is_order_independent() -> None:
    assert _json_normalize({"b": 1, "a": 2}) == _json_normalize({"a": 2, "b": 1})


# div / Melbourne timezone


def test_local_date_crosses_midnight_from_utc() -> None:
    # By zoneinfo, 2025-11-18T20:00 UTC is 2025-11-19 07:00 AEDT (+11) in
    # Melbourne: a different calendar day.
    assert _local_date("2025-11-18T20:00:00+00:00", local_timezone="Australia/Melbourne") == date(2025, 11, 19)


def test_compute_div_uses_the_local_calendar_date() -> None:
    anchor = {"date": "2025-11-18", "div": 32}
    # Same UTC-crossing case: div must be anchor+1, not anchor+0.
    session_date = _local_date("2025-11-18T20:00:00+00:00", local_timezone="Australia/Melbourne")
    assert _compute_div(session_date, div_anchor=anchor) == 33


def test_compute_div_simple_offset() -> None:
    anchor = {"date": "2025-11-18", "div": 32}
    session_date = _local_date("2025-11-25T00:00:00+00:00", local_timezone="Australia/Melbourne")
    assert _compute_div(session_date, div_anchor=anchor) == 39


def test_coerce_date_accepts_str_and_date() -> None:
    """`yaml.safe_load` on design.yaml's bare `date: 2025-11-18` scalars
    (div_anchor, medium_change_confirmed) returns `datetime.date`
    objects, not strings. `main` feeds those straight into
    `_compute_div`/`_compute_days_since_medium_change`, so both spellings
    of the same calendar date must resolve identically."""
    assert _coerce_date("2025-11-18") == date(2025, 11, 18)
    assert _coerce_date(date(2025, 11, 18)) == date(2025, 11, 18)


def test_compute_div_accepts_date_object_anchor() -> None:
    anchor = {"date": date(2025, 11, 18), "div": 32}
    session_date = _local_date("2025-11-25T00:00:00+00:00", local_timezone="Australia/Melbourne")
    assert _compute_div(session_date, div_anchor=anchor) == 39


# medium-change schedule


def test_parse_medium_change_rule() -> None:
    assert _parse_medium_change_rule("weekly_wednesday_from_2026-03-04") == date(2026, 3, 4)


def test_parse_medium_change_rule_bad_shape_raises() -> None:
    with pytest.raises(ValueError, match="does not match"):
        _parse_medium_change_rule("every_wednesday")


def test_last_scheduled_wednesday_before_start_is_none() -> None:
    start = date(2026, 3, 4)
    assert _last_scheduled_wednesday(date(2026, 2, 1), series_start=start) is None


def test_last_scheduled_wednesday_progression() -> None:
    start = date(2026, 3, 4)
    assert _last_scheduled_wednesday(start, series_start=start) == start
    assert _last_scheduled_wednesday(date(2026, 3, 17), series_start=start) == date(2026, 3, 11)
    assert _last_scheduled_wednesday(date(2026, 3, 18), series_start=start) == date(2026, 3, 18)


def test_days_since_medium_change_scheduled_when_not_confirmed() -> None:
    # 2026-04-01 is the pure weekly prediction but is not in
    # medium_change_confirmed (03-25 -> 04-08 skips it in reality), so
    # provenance must say "scheduled", not silently claim "documented".
    result = _compute_days_since_medium_change(
        date(2026, 4, 5),
        medium_change_rule="weekly_wednesday_from_2026-03-04",
        medium_change_confirmed=["2026-03-25", "2026-04-08", "2026-04-15"],
    )
    assert result == {"days_since_medium_change": 4, "provenance": "scheduled"}


def test_days_since_medium_change_documented_when_confirmed() -> None:
    result = _compute_days_since_medium_change(
        date(2026, 3, 26),
        medium_change_rule="weekly_wednesday_from_2026-03-04",
        medium_change_confirmed=["2026-03-25", "2026-04-08", "2026-04-15"],
    )
    assert result == {"days_since_medium_change": 1, "provenance": "documented"}


def test_days_since_medium_change_accepts_date_objects_in_confirmed_list() -> None:
    result = _compute_days_since_medium_change(
        date(2026, 3, 26),
        medium_change_rule="weekly_wednesday_from_2026-03-04",
        medium_change_confirmed=[date(2026, 3, 25), date(2026, 4, 8), date(2026, 4, 15)],
    )
    assert result == {"days_since_medium_change": 1, "provenance": "documented"}


def test_days_since_medium_change_before_series_start_raises() -> None:
    with pytest.raises(ValueError, match="before the medium-change series start"):
        _compute_days_since_medium_change(
            date(2026, 1, 1),
            medium_change_rule="weekly_wednesday_from_2026-03-04",
            medium_change_confirmed=[],
        )


# max_game_time_s / timeout_s (read from the file itself)


def test_extract_max_game_time_and_timeout_s() -> None:
    attrs = {"application": {"config": {"max_game_time_s": 2700, "timeout_s": 9000}}}
    assert _extract_max_game_time_and_timeout_s(attrs) == (2700.0, 9000.0)


def test_extract_max_game_time_and_timeout_s_missing_raises() -> None:
    with pytest.raises(KeyError, match="max_game_time_s"):
        _extract_max_game_time_and_timeout_s({"application": {"config": {}}})


# tick normalization / termination coherence


def test_build_gamestate_ticks() -> None:
    # gamestate_index is reconciled as its own table: classified
    # "relative" here with offset=1000, although the SDK source says a
    # data-stream index is always absolute, so the offset below applies.
    timestamps = TimestampBase(
        sampling_frequency=2.0,
        spikes=TableTimestampBase(classification="absolute", offset=0),
        stims=TableTimestampBase(classification="absolute", offset=0),
        gamestate_index=TableTimestampBase(classification="relative", offset=1000),
        motor_regions=TableTimestampBase(classification="absolute", offset=0),
    )
    ticks_raw = [
        (0, {"game_state": "IN_PLAY", "ball_state": {"y": 1.0, "hit_pos": 9.0}, "paddle_state": {"y": 2.0, "height": 4.0, "y_vel": 0.0}}),
        (4, {"game_state": "BALL_MISS", "ball_state": {"y": 1.5, "hit_pos": 9.5}, "paddle_state": {"y": 2.5, "height": 4.0, "y_vel": 0.5}}),
    ]
    ticks = _build_gamestate_ticks(
        ticks_raw, timestamps=timestamps, ball_y_key="y", paddle_y_raw_key="y", paddle_height_key="height",
        expected_hit_pos_key="hit_pos", paddle_y_vel_key="y_vel",
    )
    # (0+1000)/2=500.0, (4+1000)/2=502.0: the gamestate_index table's own
    # offset is applied, never assumed zero.
    assert [t.timestamp_s for t in ticks] == [500.0, 502.0]
    assert ticks[1].game_state == "BALL_MISS"
    assert ticks[1].ball_y == 1.5
    # paddle_centre_y = paddle_y_raw + height_px / 2:
    # the raw value is conserved, the centre is derived, never a raw
    # passthrough (2.5 + 4.0/2 = 4.5).
    assert ticks[1].paddle_y_raw == 2.5
    assert ticks[1].paddle_centre_y == 4.5


def test_build_gamestate_ticks_paddle_y_is_the_lower_edge_not_the_centre() -> None:
    """The observed `paddle_state` y-range is 0..225 with height_px=225 on a
    450 px field, so the raw value is the paddle's lower edge (+y is up in
    the game), not its centre. Treating the raw value as the centre would
    place the paddle entirely in the lower half of the field (0..225). The
    derived `paddle_centre_y` must instead land in 112.5..337.5, spanning
    the field symmetrically."""
    timestamps = TimestampBase(
        sampling_frequency=1.0,
        spikes=TableTimestampBase(classification="absolute", offset=0),
        stims=TableTimestampBase(classification="absolute", offset=0),
        gamestate_index=TableTimestampBase(classification="absolute", offset=0),
        motor_regions=TableTimestampBase(classification="absolute", offset=0),
    )
    ticks_raw = [
        # paddle at the bottom of the field (raw 0) and at the top (raw 225)
        (0, {"game_state": "IN_PLAY", "ball_state": {"y": 0.0, "hit_pos": 0.0}, "paddle_state": {"y": 0.0, "height": 225.0, "y_vel": 0.0}}),
        (1, {"game_state": "IN_PLAY", "ball_state": {"y": 450.0, "hit_pos": 450.0}, "paddle_state": {"y": 225.0, "height": 225.0, "y_vel": 0.0}}),
    ]
    ticks = _build_gamestate_ticks(
        ticks_raw, timestamps=timestamps, ball_y_key="y", paddle_y_raw_key="y", paddle_height_key="height",
        expected_hit_pos_key="hit_pos", paddle_y_vel_key="y_vel",
    )
    assert [t.paddle_y_raw for t in ticks] == [0.0, 225.0]
    assert [t.paddle_centre_y for t in ticks] == [112.5, 337.5]
    # the raw lower-edge value is never mistaken for the centre:
    assert ticks[0].paddle_centre_y != ticks[0].paddle_y_raw
    assert ticks[1].paddle_centre_y != ticks[1].paddle_y_raw


def test_build_motor_regions_ticks() -> None:
    """The payload of motor_regions.parquet: timestamps with the table's own
    offset, and every field of the decoded entry kept."""
    timestamps = TimestampBase(
        sampling_frequency=2.0,
        spikes=TableTimestampBase(classification="absolute", offset=0),
        stims=TableTimestampBase(classification="absolute", offset=0),
        gamestate_index=TableTimestampBase(classification="absolute", offset=0),
        motor_regions=TableTimestampBase(classification="relative", offset=1000),
    )
    entry = {
        "down_region_spikes": {"sums": [1.0] * 8, "means": [0.5] * 8},
        "up_region_spikes": {"sums": [2.0] * 8, "means": [1.5] * 8},
        "paddle_action": {
            "down_elecs_state": {"value": 3.0, "gain": 0.1, "recovery": 0.2, "paddle_tracking": 0.3, "paddle_gain": 1.0},
            "up_elecs_state": {"value": 7.0, "gain": 0.4, "recovery": 0.5, "paddle_tracking": 0.6, "paddle_gain": 1.0},
            "max_gain": 5.0,
            "min_gain": 1.0,
        },
    }
    motor_regions_raw = [(0, entry), (4, entry)]

    ticks = _build_motor_regions_ticks(motor_regions_raw, timestamps=timestamps)

    # (0+1000)/2=500.0, (4+1000)/2=502.0: the motor_regions table's own
    # offset is applied, never assumed zero.
    assert [t.timestamp_s for t in ticks] == [500.0, 502.0]
    assert ticks[0].down_region_spikes_sums == [1.0] * 8
    assert ticks[0].up_region_spikes_means == [1.5] * 8
    assert ticks[0].paddle_action_down_value == 3.0
    assert ticks[0].paddle_action_up_value == 7.0
    assert ticks[0].paddle_action_max_gain == 5.0


def test_build_motor_regions_ticks_bad_shape_raises() -> None:
    """An entry that does not have the expected shape stops the run; no
    default is guessed."""
    timestamps = TimestampBase(
        sampling_frequency=1.0,
        spikes=TableTimestampBase(classification="absolute", offset=0),
        stims=TableTimestampBase(classification="absolute", offset=0),
        gamestate_index=TableTimestampBase(classification="absolute", offset=0),
        motor_regions=TableTimestampBase(classification="absolute", offset=0),
    )
    bad_entry = {"down_region_spikes": {"sums": [1.0]}}  # missing everything else
    with pytest.raises(RuntimeError, match="motor_regions entry"):
        _build_motor_regions_ticks([(0, bad_entry)], timestamps=timestamps)


def test_check_termination_coherence_true() -> None:
    ticks = [
        GamestateTick(0.0, "IN_PLAY", 1.0, 2.0, 2.0, 0.0, 1.0),
        GamestateTick(1.0, "BALL_MISS", 1.0, 2.0, 2.0, 0.0, 1.0),
        GamestateTick(2.0, "POST_GAME", 1.0, 2.0, 2.0, 0.0, 1.0),
    ]
    from cl1.s01_extract import extract_game_events

    events = extract_game_events(ticks)
    result = _check_termination_coherence(ticks, events)
    assert result == {"final_game_state": "POST_GAME", "final_event_kind": "MISS", "coherent": True}


def test_check_termination_coherence_false_when_no_final_post_game() -> None:
    ticks = [
        GamestateTick(0.0, "IN_PLAY", 1.0, 2.0, 2.0, 0.0, 1.0),
        GamestateTick(1.0, "BALL_MISS", 1.0, 2.0, 2.0, 0.0, 1.0),
    ]
    from cl1.s01_extract import extract_game_events

    events = extract_game_events(ticks)
    result = _check_termination_coherence(ticks, events)
    assert result["coherent"] is False


# build_manifest integration (synthetic corpus, read_recording faked)


def _empty_raw_event_table() -> RawEventTable:
    """Stand-in for `read_recording`'s spikes/stims return when a test
    only exercises manifest fields, not `PhaseTables`. It cannot be
    `None`: `_process_one_file` also builds the `events.parquet` and
    `stims.parquet` rows, which need `timestamp` and `channel` arrays to
    filter and convert, even empty ones."""
    return RawEventTable(timestamp=np.array([], dtype=np.int64), channel=np.array([], dtype=np.uint8))


def _fake_ticks_raw() -> list[tuple[int, dict]]:
    ball_state = {"y": 1.0, "expected_hit_pos_y": 9.0}
    paddle_state = {"y": 2.0, "height": 4.0, "y_vel": 0.0}
    return [
        (0, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "IN_PLAY"}),
        (1, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "BALL_HIT_PADDLE"}),
        (2, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "IN_PLAY"}),
        (3, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "BALL_MISS"}),
        (5, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "POST_GAME"}),
    ]


_FAKE_MOTOR_REGIONS_ENTRY = {
    "down_region_spikes": {"sums": [0.0] * 8, "means": [0.0] * 8},
    "up_region_spikes": {"sums": [0.0] * 8, "means": [0.0] * 8},
    "paddle_action": {
        "down_elecs_state": {"value": 0.0, "gain": 0.0, "recovery": 0.0, "paddle_tracking": 0.0, "paddle_gain": 1.0},
        "up_elecs_state": {"value": 0.0, "gain": 0.0, "recovery": 0.0, "paddle_tracking": 0.0, "paddle_gain": 1.0},
        "max_gain": 5.0,
        "min_gain": 1.0,
    },
}
"""The shape of a decoded motor_regions entry in the campaign recordings."""


def _fake_motor_regions_raw() -> list[tuple[int, dict]]:
    """Stand-in for the `motor_regions_raw` of `read_recording`
    (`data_stream/motor_regions/index`), with the raw timestamps of
    `_fake_ticks_raw`: in the recordings both streams have the same length
    and the same first timestamp."""
    return [(t, _FAKE_MOTOR_REGIONS_ENTRY) for t, _ in _fake_ticks_raw()]


def _fake_attrs(
    *,
    session_index: int,
    created_utc: str = "2026-04-02T20:32:23+00:00",
    git_tag: str = "beta-v0.30-4",
    timeout_s: float = 9000.0,
    paddle_height_px: float = 225,
) -> dict:
    return {
        "channel_count": 64,
        "sampling_frequency": 1.0,
        "duration_frames": 10,
        "duration_seconds": 10.0,
        # Disjoint from [0, duration_frames] on purpose: the
        # fixture's spikes/stims/gamestate raw timestamps (0..5) must
        # reconcile unambiguously as "relative" against these, through
        # the per-table empirical check, not the file-level flag.
        "start_timestamp": 100,
        "end_timestamp": 110,
        "file_format": {"stim_and_spike_timestamps_relative_to_start": False},
        "created_utc": created_utc,
        "git_tag": git_tag,
        "physical_execution_id": "exec-A",
        "retry_of": None,
        "application": {
            "session_index": session_index,
            "layout": "common",
            "some_config_field": "X",
            # up/down/sensory_electrodes and config.assay_options/name: the
            # electrode map, identical across the files after the assay and
            # left out of the config-identity assert (see
            # _extract_electrode_map_for_identity).
            "up_electrodes": [50, 58],
            "down_electrodes": [48, 56],
            "sensory_electrodes": [8, 9],
            # max_game_time_s and timeout_s are read from application.config
            # (_extract_max_game_time_and_timeout_s); session_plan is the
            # phase cross-check (_assert_session_plan_coherent).
            "config": {
                "max_game_time_s": 1.0,
                "timeout_s": timeout_s,
                "update_frequency_hz": 1.0,
                "session_plan": ["game", "rest", "game"],
                "assay_options": {"feedback_electrodes": [8, 16]},
                "name": "fake config name",
                # paddle/environment_size_px/motor_decoding:
                # campaign constants, see
                # _extract_campaign_constants_for_identity. Values mirror
                # the real corpus (225 px height, constant; 450x720 field).
                "paddle": {
                    "init_paddle_height_px": paddle_height_px,
                    "height_increment_px": 0,
                    "height_decrement_px": 0,
                },
                "environment_size_px": {"width": 720, "height": 450},
                "motor_decoding": {
                    "motor_regions_min_diff": 0.0,
                    "is_burst_based": True,
                    "average_window_s": 5.0,
                    "react_window_s": 0.5,
                    "use_consensus_scaling": True,
                },
            },
        },
    }


def test_build_manifest_synthetic_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "2026-04-02_20-32-23.028+00-00"
    folder.mkdir()
    g1 = folder / "ts1_00000_game.h5"
    rest = folder / "ts2_00000_rest.h5"
    g2 = folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy .h5 content")
    paths = [g1, rest, g2]

    session_index_by_path = {g1: 0, rest: 1, g2: 2}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [f"{folder.name},pong_777,analysis,analysis,"],
    )

    result = build_manifest(
        paths,
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0, registry_rows=1, ledger_rows=1),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path),
    )

    assert len(result["corpus"]) == 3
    assert len(result["attempt_ledger"]) == 1
    assert result["attempt_ledger"][0].termination_cause == "completed_analysed"
    assert result["attempt_ledger"][0].n_h5_store == 3
    assert len(result["registry_all"]) == 1
    assert result["config"] == {
        "some_config_field": "X",
        "layout": "common",
        "config": {
            "max_game_time_s": 1.0,
            "update_frequency_hz": 1.0,
            "session_plan": ["game", "rest", "game"],
            "paddle": {
                "init_paddle_height_px": 225,
                "height_increment_px": 0,
                "height_decrement_px": 0,
            },
            "environment_size_px": {"width": 720, "height": 450},
            "motor_decoding": {
                "motor_regions_min_diff": 0.0,
                "is_burst_based": True,
                "average_window_s": 5.0,
                "react_window_s": 0.5,
                "use_consensus_scaling": True,
            },
        },
    }
    assert result["electrode_map"] == {
        "up_electrodes": [50, 58],
        "down_electrodes": [48, 56],
        "sensory_electrodes": [8, 9],
        "assay_options": {"feedback_electrodes": [8, 16]},
        "name": "fake config name",
    }
    assert result["detector_version"] == "beta-v0.30-4"
    # paddle_height_px, environment_size_px and
    # motor_decoding, verified constant across the corpus.
    assert result["campaign_constants"] == {
        "paddle_height_px": 225,
        "paddle_height_increment_px": 0,
        "paddle_height_decrement_px": 0,
        "environment_size_px": {"width": 720, "height": 450},
        "motor_decoding": {
            "motor_regions_min_diff": 0.0,
            "is_burst_based": True,
            "average_window_s": 5.0,
            "react_window_s": 0.5,
            "use_consensus_scaling": True,
        },
    }
    assert sorted(row.phase_ordinal for row in result["corpus"]) == [0, 1, 2]

    row: ManifestRow = result["corpus"][0]
    assert row.phase_duration_s == 5.0
    assert row.tail_s == pytest.approx(4.0)
    assert row.physical_execution_id == "exec-A"
    assert row.recording_duration_s == 10.0
    assert row.termination["coherent"] is True
    assert not hasattr(row, "is_failed_timeout")  # never on ManifestRow
    assert row.detector_version == "beta-v0.30-4"
    assert row.session_order == 0  # the one analysis folder here
    assert row.analysis_code_hash == "test-analysis-code-hash"
    assert row.analysis_code_hash_source == "content_sha256"
    assert row.git_commit == "test-git-commit"
    assert row.config_sha256 == "test-config-sha256"
    expected_session_date = _local_date("2026-04-02T20:32:23+00:00", local_timezone="Australia/Melbourne")
    expected_div = _compute_div(expected_session_date, div_anchor=_cohort_kwargs()["div_anchor"])
    assert row.div == expected_div


def test_build_manifest_attempt_ledger_includes_non_analysis_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The attempt ledger has a row for every registry folder: a
    not_analysed folder with no `.h5` file still gets its row, classified
    from `device_run_history.csv` rather than from the
    registry's `attempt_outcome`. `registry_all` lists every registry
    folder."""
    folder_a = tmp_path / "2026-04-02_20-32-23.028+00-00"
    folder_b = tmp_path / "2026-04-03_20-32-23.028+00-00"
    paths: list[Path] = []
    session_index_by_path: dict[Path, int] = {}
    for folder in (folder_a, folder_b):
        folder.mkdir()
        g1 = folder / "ts1_00000_game.h5"
        rest = folder / "ts2_00000_rest.h5"
        g2 = folder / "ts3_00000_game.h5"
        for f, idx in ((g1, 0), (rest, 1), (g2, 2)):
            f.write_bytes(b"dummy .h5 content")
            session_index_by_path[f] = idx
        paths.extend([g1, rest, g2])

    # A recording-error attempt (no .h5 file, so never
    # in `paths`, console_status="Failed") and a plain not_analysed attempt
    # that completed on the device but wasn't transferred to the local
    # store (no .h5 file either, console_status="Completed"): neither has
    # anything for build_manifest to iterate, both are classified purely
    # from device_run_history_rows.
    error_folder = "2026-04-06_16-27-11.215+00-00"
    not_in_store_folder = "2026-05-07_09-00-00.000+00-00"

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [
            f"{folder_a.name},pong_777,analysis,analysis,",
            f"{folder_b.name},pong_778,analysis,analysis,",
            f"{error_folder},,not_analysed,failed,zero .h5 -- failed attempt",
            f"{not_in_store_folder},,not_analysed,not_analysed,completed on device, not transferred",
        ],
    )

    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-04-06 16:27", end_utc="2026-04-06 17:12",
            duration_raw="45m", status="Failed", app="Pong",
            config="Game Rest Game BYCN standard",
        ),
        DeviceRunHistoryRow(
            start_utc="2026-05-07 09:00", end_utc="2026-05-07 11:16",
            duration_raw="2h 16m", status="Completed", app="Pong",
            config="Game Rest Game BYCN standard",
        ),
    ]

    result = build_manifest(
        paths,
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=2, files=6, failed_runs=1, registry_rows=4, ledger_rows=4),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )

    # manifest.parquet is exactly the analysis phase rows: no
    # attempt without a `.h5` has anything to describe there.
    assert len(result["corpus"]) == 6
    assert {r.level for r in result["corpus"]} == {"analysis"}

    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert len(ledger) == 4  # 2 analysis + the 2 not_analysed: every registry folder
    assert ledger[folder_a.name].termination_cause == "completed_analysed"
    assert ledger[folder_a.name].n_h5_store == 3
    assert ledger[error_folder].termination_cause == "recording_error_end_G1"
    assert ledger[error_folder].n_h5_store == 0
    assert ledger[error_folder].console_status == "Failed"
    assert ledger[not_in_store_folder].termination_cause == "completed_recordings_not_in_store"
    assert ledger[not_in_store_folder].n_h5_store == 0
    assert ledger[not_in_store_folder].console_status == "Completed"

    registry_folders = {r["folder_utc"] for r in result["registry_all"]}
    assert registry_folders == {folder_a.name, folder_b.name, error_folder, not_in_store_folder}
    registry_causes = {r["folder_utc"]: r["termination_cause"] for r in result["registry_all"]}
    assert registry_causes[error_folder] == "recording_error_end_G1"


def test_build_manifest_detector_version_mismatch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """detector_version (git_tag) must be
    identical across the 78 analysis files, asserted the same way as
    config/electrode-map identity. A mismatch stops the run."""
    folder = tmp_path / "2026-04-02_20-32-23.028+00-00"
    folder.mkdir()
    g1 = folder / "ts1_00000_game.h5"
    rest = folder / "ts2_00000_rest.h5"
    g2 = folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy .h5 content")
    paths = [g1, rest, g2]

    session_index_by_path = {g1: 0, rest: 1, g2: 2}
    git_tag_by_path = {g1: "beta-v0.30-4", rest: "beta-v0.30-4", g2: "beta-v0.30-5"}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(
                session_index=session_index_by_path[path],
                git_tag=git_tag_by_path[path],
            ),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [f"{folder.name},pong_777,analysis,analysis,"],
    )

    with pytest.raises(ValueError, match="detector_version"):
        build_manifest(
            paths,
            registry,
            expected_channels=_expected_channels(),
            corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0),
            **_cohort_kwargs(),
            **_code_hash_kwargs(),
            **_ledger_kwargs(tmp_path),
        )


def test_build_manifest_campaign_constants_mismatch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """paddle_height_px must be identical across the
    78 analysis files, and a mismatch stops the run. Caught by the general
    config-identity assert (paddle_height_px is a subset of
    application.config, which that assert already covers byte-for-byte),
    not a separate check: a drift here is a config drift."""
    folder = tmp_path / "2026-04-02_20-32-23.028+00-00"
    folder.mkdir()
    g1 = folder / "ts1_00000_game.h5"
    rest = folder / "ts2_00000_rest.h5"
    g2 = folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy .h5 content")
    paths = [g1, rest, g2]

    session_index_by_path = {g1: 0, rest: 1, g2: 2}
    paddle_height_by_path = {g1: 225, rest: 225, g2: 300}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(
                session_index=session_index_by_path[path],
                paddle_height_px=paddle_height_by_path[path],
            ),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [f"{folder.name},pong_777,analysis,analysis,"],
    )

    with pytest.raises(ValueError, match="config identity"):
        build_manifest(
            paths,
            registry,
            expected_channels=_expected_channels(),
            corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0),
            **_cohort_kwargs(),
            **_code_hash_kwargs(),
            **_ledger_kwargs(tmp_path),
        )


def _two_session_paths_and_registry(tmp_path: Path) -> tuple[list[Path], dict[Path, int], Path]:
    """Two analysis folders (3 files each), for the identity asserts that
    need more than one session."""
    folder_a = tmp_path / "2026-05-04_00-28-02.871+00-00"
    folder_b = tmp_path / "2026-04-02_20-32-23.028+00-00"
    paths = []
    session_index_by_path: dict[Path, int] = {}
    for folder in (folder_a, folder_b):
        folder.mkdir()
        g1 = folder / "ts1_00000_game.h5"
        rest = folder / "ts2_00000_rest.h5"
        g2 = folder / "ts3_00000_game.h5"
        for f, idx in ((g1, 0), (rest, 1), (g2, 2)):
            f.write_bytes(b"dummy .h5 content")
            session_index_by_path[f] = idx
        paths.extend([g1, rest, g2])

    registry = _write_registry(
        tmp_path,
        [
            f"{folder_a.name},pong_778,analysis,analysis,",
            f"{folder_b.name},pong_777,analysis,analysis,",
        ],
    )
    return paths, session_index_by_path, registry


def test_build_manifest_timeout_s_mismatch_within_a_session_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three files of a session must agree on timeout_s: a G2 file with
    another run-time limit than its G1 and REST stops the run."""
    paths, session_index_by_path, registry = _two_session_paths_and_registry(tmp_path)

    def fake_read_recording(path: Path):
        session_index = session_index_by_path[path]
        timeout_s = 10800.0 if path.parent.name.startswith("2026-05-04") and session_index == 2 else 9000.0
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index, timeout_s=timeout_s),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    with pytest.raises(ValueError, match="timeout_s identity"):
        build_manifest(
            paths,
            registry,
            expected_channels=_expected_channels(),
            corpus_spec=_corpus_spec(sessions=2, files=6, failed_runs=0, registry_rows=2, ledger_rows=2),
            **_cohort_kwargs(),
            **_code_hash_kwargs(),
            **_ledger_kwargs(tmp_path),
        )


def test_build_manifest_sessions_may_differ_in_timeout_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run-time limit can change between sessions (10,800 s from 2 May,
    9,000 s before): build_manifest does not stop, and the ledger gives each
    session its own value."""
    paths, session_index_by_path, registry = _two_session_paths_and_registry(tmp_path)
    timeout_s_by_folder = {
        "2026-05-04_00-28-02.871+00-00": 10800.0,
        "2026-04-02_20-32-23.028+00-00": 9000.0,
    }

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(
                session_index=session_index_by_path[path],
                timeout_s=timeout_s_by_folder[path.parent.name],
            ),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    result = build_manifest(
        paths,
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=2, files=6, failed_runs=0, registry_rows=2, ledger_rows=2),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path),
    )
    assert len(result["corpus"]) == 6
    assert "timeout_s" not in result["config"]["config"]
    assert {r.folder_utc: r.timeout_s for r in result["attempt_ledger"]} == timeout_s_by_folder


def test_write_outputs_leaves_no_manifest_when_it_stops_halfway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest of an earlier run is removed before the tables are
    written, and the new one is written last: a run that stops halfway
    leaves no manifest beside tables of another run."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "manifest.parquet").write_bytes(b"manifest of an earlier run")

    def out_of_memory(phase_tables):
        raise MemoryError

    monkeypatch.setattr(s01_extract, "_events_dataframe", out_of_memory)
    with pytest.raises(MemoryError):
        write_outputs({"phase_tables": {}, "corpus": []}, output_dir=output_dir, h5_root=tmp_path)
    assert not (output_dir / "manifest.parquet").exists()


def test_write_outputs_creates_all_six_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """s01 must materialize session_meta.json and the six parquet files
    manifest.parquet, events.parquet, stims.parquet, ticks.parquet,
    game_events.parquet and motor_regions.parquet on disk: build_manifest's
    in-memory return dict alone does not satisfy the output contract."""
    folder = tmp_path / "2026-04-02_20-32-23.028+00-00"
    folder.mkdir()
    g1 = folder / "ts1_00000_game.h5"
    rest = folder / "ts2_00000_rest.h5"
    g2 = folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy .h5 content")
    paths = [g1, rest, g2]
    session_index_by_path = {g1: 0, rest: 1, g2: 2}

    def fake_read_recording(path: Path):
        spikes = RawEventTable(
            timestamp=np.array([0, 1, 2], dtype=np.int64),
            # All measuring channels: ground/reference (here [0,7,56,63]/[4])
            # must be silent in the spikes table, see
            # test_assert_ground_reference_silent_raises_on_ground_event and
            # _on_reference_event in test_s01_extract.py.
            channel=np.array([10, 11, 12], dtype=np.uint8),
        )
        stims = RawEventTable(
            timestamp=np.array([0, 0], dtype=np.int64), channel=np.array([1, 2], dtype=np.uint8)
        )
        return (
            spikes,
            stims,
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(tmp_path, [f"{folder.name},pong_777,analysis,analysis,"])

    result = build_manifest(
        paths,
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0, registry_rows=1, ledger_rows=1),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path),
    )

    output_dir = tmp_path / "output"
    write_outputs(result, output_dir=output_dir, h5_root=tmp_path)

    for name in (
        "manifest.parquet",
        "events.parquet",
        "stims.parquet",
        "ticks.parquet",
        "game_events.parquet",
        "motor_regions.parquet",
        "session_meta.json",
    ):
        assert (output_dir / name).exists(), name

    # diagnostics/attempt_ledger.csv and registry_all.csv must
    # also be written.
    attempt_ledger_csv = pd.read_csv(output_dir / "diagnostics" / "attempt_ledger.csv")
    assert len(attempt_ledger_csv) == 1
    assert list(attempt_ledger_csv.columns) == [
        "folder_utc", "launch_utc", "session_day_utc", "measure_id", "level",
        "protocol_launch", "console_status", "console_duration_s", "timeout_s", "n_h5_store",
        "n_h5_device", "phase_duration_s_G1", "phase_duration_s_Rest", "phase_duration_s_G2",
        "tail_s_G1", "tail_s_Rest", "tail_s_G2", "killed_phase", "session_day_outcome",
        "termination_cause", "termination_cause_source", "relaunch_of", "note",
    ]
    assert attempt_ledger_csv.loc[0, "termination_cause"] == "completed_analysed"

    registry_all_csv = pd.read_csv(output_dir / "diagnostics" / "registry_all.csv")
    assert len(registry_all_csv) == 1
    assert "termination_cause" in registry_all_csv.columns

    manifest = pd.read_parquet(output_dir / "manifest.parquet")
    assert len(manifest) == 3
    assert set(manifest["phase"]) == {"G1", "REST", "G2"}
    # `path` is relative to h5_root, never this machine's absolute path.
    assert set(manifest["path"]) == {
        str(Path(folder.name) / "ts1_00000_game.h5"),
        str(Path(folder.name) / "ts2_00000_rest.h5"),
        str(Path(folder.name) / "ts3_00000_game.h5"),
    }
    assert "git_commit" in manifest.columns

    session_meta = json.loads((output_dir / "session_meta.json").read_text(encoding="utf-8"))
    # session_meta.json's own top-level keys are relative too.
    assert set(session_meta.keys()) == {
        str(Path(folder.name) / "ts1_00000_game.h5"),
        str(Path(folder.name) / "ts2_00000_rest.h5"),
        str(Path(folder.name) / "ts3_00000_game.h5"),
    }

    events = pd.read_parquet(output_dir / "events.parquet")
    assert len(events) == 3 * 3  # 3 measuring-channel spikes per file, 3 files
    assert set(events["channel"]) == {10, 11, 12}

    stims = pd.read_parquet(output_dir / "stims.parquet")
    assert len(stims) == 1 * 3  # multi-channel command at t=0 collapses to one row per file

    ticks = pd.read_parquet(output_dir / "ticks.parquet")
    assert len(ticks) == 5 * 3  # 5 synthetic ticks per file
    # paddle_y_vel_px_per_frame exists in
    # ticks.parquet and is not entirely NA.
    assert "paddle_y_vel_px_per_frame" in ticks.columns
    assert ticks["paddle_y_vel_px_per_frame"].notna().any()

    game_events = pd.read_parquet(output_dir / "game_events.parquet")
    assert len(game_events) == 2 * 3  # HIT + MISS transition per file
    assert set(game_events["kind"]) == {"HIT", "MISS"}
    # expected_hit_pos_y_px exists in
    # game_events.parquet and is not entirely NA.
    assert "expected_hit_pos_y_px" in game_events.columns
    assert game_events["expected_hit_pos_y_px"].notna().any()

    motor_regions = pd.read_parquet(output_dir / "motor_regions.parquet")
    assert len(motor_regions) == 5 * 3  # 5 synthetic motor_regions ticks per file
    assert "paddle_action_down_value" in motor_regions.columns
    assert "paddle_action_up_value" in motor_regions.columns
    assert len(motor_regions["down_region_spikes_sums"].iloc[0]) == 8

    session_meta = json.loads((output_dir / "session_meta.json").read_text(encoding="utf-8"))
    assert len(session_meta) == 3
    assert all("introspection_asserts" in entry for entry in session_meta.values())


def test_build_manifest_unresolved_level_folder_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "2026-05-01_00-00-00.000+00-00"
    folder.mkdir()
    f = folder / "ts_00000_game.h5"
    f.write_bytes(b"x")

    def fake_read_recording(path: Path):
        raise AssertionError("must not be called for an unresolved-level folder")

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [
            *[f"a{i},,analysis,analysis," for i in range(26)],
            f"{folder.name},,,,candidate",
        ],
    )

    with pytest.raises(ValueError, match="blank level"):
        build_manifest(
            [f],
            registry,
            expected_channels=_expected_channels(),
            corpus_spec=_corpus_spec(sessions=26, files=78),
            **_cohort_kwargs(),
            **_code_hash_kwargs(),
            **_ledger_kwargs(tmp_path),
        )


def test_build_manifest_folder_missing_from_registry_raises(tmp_path: Path) -> None:
    folder = tmp_path / "not_in_registry"
    folder.mkdir()
    f = folder / "ts.h5"
    f.write_bytes(b"x")
    registry = _write_registry(tmp_path, ["some_other_folder,,analysis,analysis,"])

    with pytest.raises(ValueError, match="no entry in the session registry"):
        build_manifest(
            [f],
            registry,
            expected_channels=_expected_channels(),
            corpus_spec=_corpus_spec(sessions=1, files=1, failed_runs=0),
            **_cohort_kwargs(),
            **_code_hash_kwargs(),
            **_ledger_kwargs(tmp_path),
        )


_REAL_NOT_ANALYSED_FOLDERS = (
    "2026-04-22_08-51-51.041+00-00",
    "2026-04-24_08-29-43.714+00-00",
    "2026-04-26_17-15-32.177+00-00",
    "2026-04-29_09-24-15.886+00-00",
    "2026-04-30_10-49-29.703+00-00",
    "2026-05-01_16-52-05.477+00-00",
    "2026-05-01_22-03-43.540+00-00",
    "2026-05-02_07-05-50.711+00-00",
    "2026-05-04_17-59-37.103+00-00",
)
"""The real registry's 9 non-analysis folders (8 not_analysed + 1 extension),
all in `attempt_ledger.csv`."""


def test_build_manifest_real_registry_with_only_analysis_paths_succeeds_but_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real registry with the paths of one analysis folder (pong_002).
    build_manifest succeeds for the analysis side: its checks on analysis
    folders cover the folders in `paths`, not the whole registry, so the
    manifest holds 3 of the 78 files and the acceptance on the full
    campaign is left to the caller. The ledger's 9 non-analysis folders do
    not depend on `paths`: they come from the registry, `h5_root` and the
    device run history. The test gives those 9 real folder names a
    synthetic device history (all "Completed", standard configuration) and
    no local `.h5` file under `h5_root=tmp_path`, so each one resolves to
    `completed_recordings_not_in_store` (Completed on the device, 0 files
    in store)."""
    # Deliberately not pong_001 (2026-03-28_17-46-32.946+00-00): that
    # folder is the assay itself, excluded from the post-assay map-identity
    # check, which would leave zero files to compare and raise
    # for an unrelated reason. pong_002 is an ordinary analysis folder.
    folder = tmp_path / "2026-03-30_16-15-17.205+00-00"
    folder.mkdir()
    g1 = folder / "ts1_00000_game.h5"
    rest = folder / "ts2_00000_rest.h5"
    g2 = folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy")
    paths = [g1, rest, g2]
    session_index_by_path = {g1: 0, rest: 1, g2: 2}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc=f"{folder_utc[:10]} {folder_utc[11:13]}:{folder_utc[14:16]}",
            end_utc="", duration_raw="2h 16m", status="Completed", app="Pong",
            config="Game Rest Game BYCN standard",
        )
        for folder_utc in _REAL_NOT_ANALYSED_FOLDERS
    ]

    # Reused pong_002's real folder_utc so this
    # exercises the actual registry row, not a synthetic one.
    result = build_manifest(
        paths,
        _REAL_REGISTRY,
        expected_channels=_expected_channels(),
        # ledger_rows=10, not the full 35: only the analysis side is
        # scoped to `corpus_rows` (1 folder processed here). The 9
        # non-analysis folders (8 not_analysed + 1 extension) are
        # registry-wide regardless of `paths`, same as `registry_all`.
        corpus_spec=_corpus_spec(sessions=26, files=3, failed_runs=0, registry_rows=35, ledger_rows=10),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )
    # sessions=26 still required by _validate_registry against the real
    # registry (26 analysis rows); files=3 reflects only this one folder
    # passed in `paths`.
    assert len(result["corpus"]) == 3
    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert len(ledger) == 10
    assert set(ledger) == {folder.name, *_REAL_NOT_ANALYSED_FOLDERS}
    assert all(
        ledger[f].termination_cause == "completed_recordings_not_in_store"
        for f in _REAL_NOT_ANALYSED_FOLDERS
    )


# attempt_ledger reconstruction


def test_parse_console_duration_s_formats() -> None:
    assert _parse_console_duration_s("2h 16m") == pytest.approx(2 * 3600 + 16 * 60)
    assert _parse_console_duration_s("45m") == pytest.approx(45 * 60)
    assert _parse_console_duration_s("13h 42m") == pytest.approx(13 * 3600 + 42 * 60)
    assert _parse_console_duration_s("3h 0m") == pytest.approx(3 * 3600)
    assert _parse_console_duration_s("N/A") is None


def test_parse_console_duration_s_malformed_raises() -> None:
    with pytest.raises(ValueError):
        _parse_console_duration_s("2 hours 16 minutes")


def test_folder_utc_minute_key_matches_device_history_format() -> None:
    # The folder name's HH-MM-SS uses hyphens; the device history table's
    # own start_utc column uses HH:MM. The conversion turns the hyphen between
    # hour and minute into a colon and keeps the hyphens of the date.
    assert _folder_utc_minute_key("2026-05-04_17-59-37.103+00-00") == "2026-05-04 17:59"


def _fake_ticks_raw_ending_at(last_timestamp_s: int) -> list[tuple[int, dict]]:
    """Same state sequence as `_fake_ticks_raw` (IN_PLAY -> HIT -> IN_PLAY
    -> MISS -> POST_GAME), stretched so the phase spans
    `[0, last_timestamp_s]`. A test can then set `duration_s` (here,
    `sampling_frequency=1.0` in `_fake_attrs` maps raw timestamps 1:1 to
    seconds) for the G2-completeness check, without touching the
    unrelated `max_game_time_s` fixture field."""
    ball_state = {"y": 1.0, "expected_hit_pos_y": 9.0}
    paddle_state = {"y": 2.0, "height": 4.0, "y_vel": 0.0}
    return [
        (0, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "IN_PLAY"}),
        (1, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "BALL_HIT_PADDLE"}),
        (2, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "IN_PLAY"}),
        (last_timestamp_s - 1, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "BALL_MISS"}),
        (last_timestamp_s, {"ball_state": ball_state, "paddle_state": paddle_state, "game_state": "POST_GAME"}),
    ]


def _write_one_analysis_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, folder_name: str = "2026-04-02_20-32-23.028+00-00",
    measure_id: str = "pong_777",
) -> tuple[str, str]:
    """A single minimal analysis folder + registry row + monkeypatched
    `read_recording`. `build_manifest`'s config/electrode-map identity
    asserts need at least one analysis file to compare, whatever a ledger
    test exercises. Returns `(registry_row_csv_line, folder_name)`."""
    folder = tmp_path / folder_name
    folder.mkdir()
    g1, rest, g2 = folder / "ts1_00000_game.h5", folder / "ts2_00000_rest.h5", folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy")
    session_index_by_path = {g1: 0, rest: 1, g2: 2}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)
    return f"{folder_name},{measure_id},analysis,analysis,", folder_name


def _write_not_analysed_folder(tmp_path: Path, folder_name: str) -> tuple[Path, Path, Path]:
    """A not_analysed-shaped 3-file folder (G1/REST/G2) of placeholder
    `.h5` files. `fake_read_recording` (monkeypatched) supplies their
    content: the files only need to exist for `_build_attempt_ledger`'s own
    `glob("*.h5")` to find them."""
    folder = tmp_path / folder_name
    folder.mkdir()
    g1, rest, g2 = folder / "ts1_00000_game.h5", folder / "ts2_00000_rest.h5", folder / "ts3_00000_game.h5"
    for f in (g1, rest, g2):
        f.write_bytes(b"dummy .h5 content")
    return g1, rest, g2


def test_build_attempt_ledger_stops_on_a_launch_without_its_g1_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timeout_s of a launch outside the analysis set comes from its G1
    file. A launch with REST and G2 files but no G1 file stops the run: the
    value of another phase is never taken instead."""
    analysis_row, _ = _write_one_analysis_folder(tmp_path, monkeypatch)
    analysis_paths = sorted((tmp_path / "2026-04-02_20-32-23.028+00-00").glob("*.h5"))
    folder = tmp_path / "2026-04-24_08-29-43.714+00-00"
    folder.mkdir()
    rest, g2 = folder / "ts2_00000_rest.h5", folder / "ts3_00000_game.h5"
    for f in (rest, g2):
        f.write_bytes(b"dummy .h5 content")
    session_index_by_path = {**{p: i for i, p in enumerate(analysis_paths)}, rest: 1, g2: 2}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)
    registry = _write_registry(tmp_path, [analysis_row, f"{folder.name},,not_analysed,not_analysed,"])
    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-04-24 08:29", end_utc="", duration_raw="2h 30m",
            status="Timed out", app="Pong", config="Game Rest Game BYCN standard",
        ),
    ]
    with pytest.raises(KeyError, match="G1"):
        build_manifest(
            analysis_paths,
            registry,
            expected_channels=_expected_channels(),
            corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0, registry_rows=2, ledger_rows=2),
            **_cohort_kwargs(),
            **_code_hash_kwargs(),
            **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
        )


def test_build_attempt_ledger_timed_out_g2_windows_complete_vs_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `console_status="Timed out"` folder is classified
    `run_time_limit_G2_windows_complete` when G2's own duration reaches
    `analysis_window_s`, `run_time_limit_G2_incomplete` otherwise.
    `killed_phase` is G2's `session_index` in both cases."""
    analysis_folder = tmp_path / "2026-04-02_20-32-23.028+00-00"
    analysis_folder.mkdir()
    a1, a2, a3 = (analysis_folder / f"ts{i}_00000_{k}.h5" for i, k in ((1, "game"), (2, "rest"), (3, "game")))
    for f in (a1, a2, a3):
        f.write_bytes(b"dummy")

    complete_g1, complete_rest, complete_g2 = _write_not_analysed_folder(tmp_path, "2026-04-24_08-29-43.714+00-00")
    incomplete_g1, incomplete_rest, incomplete_g2 = _write_not_analysed_folder(tmp_path, "2026-04-26_17-15-32.177+00-00")
    complete_folder, incomplete_folder = complete_g1.parent, incomplete_g1.parent

    session_index_by_path: dict[Path, int] = {
        a1: 0, a2: 1, a3: 2,
        complete_g1: 0, complete_rest: 1, complete_g2: 2,
        incomplete_g1: 0, incomplete_rest: 1, incomplete_g2: 2,
    }
    last_ts_by_path: dict[Path, int] = {
        complete_g1: 5, complete_rest: 5, complete_g2: 2700,
        incomplete_g1: 5, incomplete_rest: 5, incomplete_g2: 1000,
    }

    def fake_read_recording(path: Path):
        last_ts = last_ts_by_path.get(path, 5)
        attrs = _fake_attrs(session_index=session_index_by_path[path])
        # raw gamestate timestamps must reconcile as relative
        # ([0, duration_frames]) or absolute ([start_timestamp,
        # end_timestamp]): stretch duration_frames to cover a G2 phase
        # long enough to test the 2700 s window-completeness boundary.
        attrs["duration_frames"] = max(attrs["duration_frames"], last_ts)
        attrs["duration_seconds"] = float(attrs["duration_frames"]) / attrs["sampling_frequency"]
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw_ending_at(last_ts),
            attrs,
            [(t, _FAKE_MOTOR_REGIONS_ENTRY) for t, _ in _fake_ticks_raw_ending_at(last_ts)],
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [
            f"{analysis_folder.name},pong_777,analysis,analysis,",
            f"{complete_folder.name},,not_analysed,not_analysed,",
            f"{incomplete_folder.name},,not_analysed,not_analysed,",
        ],
    )
    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-04-24 08:29", end_utc="", duration_raw="2h 30m",
            status="Timed out", app="Pong", config="Game Rest Game BYCN standard",
        ),
        DeviceRunHistoryRow(
            start_utc="2026-04-26 17:15", end_utc="", duration_raw="2h 30m",
            status="Timed out", app="Pong", config="Game Rest Game BYCN standard",
        ),
    ]

    result = build_manifest(
        [a1, a2, a3],
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0, registry_rows=3, ledger_rows=3),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )
    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert ledger[complete_folder.name].termination_cause == "run_time_limit_G2_windows_complete"
    assert ledger[complete_folder.name].killed_phase == 2
    assert ledger[complete_folder.name].phase_duration_s_G2 == pytest.approx(2700.0)
    assert ledger[incomplete_folder.name].termination_cause == "run_time_limit_G2_incomplete"
    assert ledger[incomplete_folder.name].killed_phase == 2


def test_build_attempt_ledger_other_configuration_test_takes_priority_over_not_in_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`2026-05-07_23-54`'s real case: `Completed` on the device
    with zero local `.h5` files and a non-standard config. The config
    check must win: `other_configuration_test`, not
    `completed_recordings_not_in_store`."""
    analysis_row, analysis_folder = _write_one_analysis_folder(tmp_path, monkeypatch)
    g1, rest, g2 = (
        tmp_path / analysis_folder / "ts1_00000_game.h5",
        tmp_path / analysis_folder / "ts2_00000_rest.h5",
        tmp_path / analysis_folder / "ts3_00000_game.h5",
    )
    # Dated inside the campaign and not_analysed, unlike the real
    # post-campaign launch: a post-campaign folder never reaches the
    # ledger, and the priority rule under test (config check before
    # not-in-store check) does not depend on `level`.
    folder_utc = "2026-04-07_23-54-27.099+00-00"
    registry = _write_registry(tmp_path, [analysis_row, f"{folder_utc},,not_analysed,failed,"])
    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-04-07 23:54", end_utc="2026-04-08 00:02", duration_raw="8m",
            status="Completed", app="Pong", config="Game Rest Game BYCY testing app",
        ),
    ]
    result = build_manifest(
        [g1, rest, g2],
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=1, registry_rows=2, ledger_rows=2),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )
    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert ledger[folder_utc].termination_cause == "other_configuration_test"
    assert ledger[folder_utc].protocol_launch is False


def test_build_attempt_ledger_timeout_s_not_in_store_when_no_h5_and_no_config_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`timeout_s` is the literal string `"not_in_store"` when
    neither a readable `.h5` nor a sidecar `config.json` exists, never a
    presumed value."""
    analysis_row, analysis_folder = _write_one_analysis_folder(tmp_path, monkeypatch)
    g1, rest, g2 = (
        tmp_path / analysis_folder / "ts1_00000_game.h5",
        tmp_path / analysis_folder / "ts2_00000_rest.h5",
        tmp_path / analysis_folder / "ts3_00000_game.h5",
    )
    # Dated inside the campaign and not_analysed, unlike the real
    # post-campaign launch: a post-campaign folder never reaches the
    # ledger, and the not-in-store `timeout_s` fallback under test does
    # not depend on `level`.
    folder_utc = "2026-04-06_16-27-11.215+00-00"
    registry = _write_registry(tmp_path, [analysis_row, f"{folder_utc},,not_analysed,failed,"])
    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-04-06 16:27", end_utc="2026-04-06 17:12", duration_raw="45m",
            status="Failed", app="Pong", config="Game Rest Game BYCN standard",
        ),
    ]
    result = build_manifest(
        [g1, rest, g2],
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=1, registry_rows=2, ledger_rows=2),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )
    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert ledger[folder_utc].termination_cause == "recording_error_end_G1"
    assert ledger[folder_utc].timeout_s == "not_in_store"


def test_build_attempt_ledger_timeout_s_from_config_json_when_no_h5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`timeout_s` falls back to a sidecar `config.json` when no
    `.h5` is readable but the JSON file exists on disk (e.g. a not_analysed
    folder whose recording was never transferred)."""
    analysis_row, analysis_folder = _write_one_analysis_folder(tmp_path, monkeypatch)
    g1, rest, g2 = (
        tmp_path / analysis_folder / "ts1_00000_game.h5",
        tmp_path / analysis_folder / "ts2_00000_rest.h5",
        tmp_path / analysis_folder / "ts3_00000_game.h5",
    )
    folder_utc = "2026-05-09_00-00-00.000+00-00"
    folder = tmp_path / folder_utc
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"timeout_s": 9000}), encoding="utf-8")

    registry = _write_registry(tmp_path, [analysis_row, f"{folder_utc},,not_analysed,not_analysed,"])
    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-05-09 00:00", end_utc="", duration_raw="45m",
            status="Failed", app="Pong", config="Game Rest Game BYCN standard",
        ),
    ]
    result = build_manifest(
        [g1, rest, g2],
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=0, registry_rows=2, ledger_rows=2),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )
    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert ledger[folder_utc].timeout_s == pytest.approx(9000.0)


def test_build_attempt_ledger_relaunch_of_same_day_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-UTC-day pair (a not_analysed attempt, then a same-day
    analysis retry) shares one `session_day_outcome` (="completed", the
    retry succeeded) and the later folder's `relaunch_of` points at the
    earlier one."""
    not_analysed_folder = tmp_path / "2026-04-22_08-51-51.041+00-00"
    analysis_folder = tmp_path / "2026-04-22_10-16-19.180+00-00"
    not_analysed_folder.mkdir()
    analysis_folder.mkdir()
    a1, a2, a3 = (analysis_folder / f"ts{i}_00000_{k}.h5" for i, k in ((1, "game"), (2, "rest"), (3, "game")))
    for f in (a1, a2, a3):
        f.write_bytes(b"dummy")
    session_index_by_path = {a1: 0, a2: 1, a3: 2}

    def fake_read_recording(path: Path):
        return (
            _empty_raw_event_table(),
            _empty_raw_event_table(),
            _fake_ticks_raw(),
            _fake_attrs(session_index=session_index_by_path[path]),
            _fake_motor_regions_raw(),
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    registry = _write_registry(
        tmp_path,
        [
            f"{not_analysed_folder.name},,not_analysed,failed,",
            f"{analysis_folder.name},pong_019,analysis,analysis,",
        ],
    )
    device_run_history_rows = [
        DeviceRunHistoryRow(
            start_utc="2026-04-22 08:51", end_utc="2026-04-22 09:37", duration_raw="45m",
            status="Failed", app="Pong", config="Game Rest Game BYCN standard",
        ),
    ]
    result = build_manifest(
        [a1, a2, a3],
        registry,
        expected_channels=_expected_channels(),
        corpus_spec=_corpus_spec(sessions=1, files=3, failed_runs=1, registry_rows=2, ledger_rows=2),
        **_cohort_kwargs(),
        **_code_hash_kwargs(),
        **_ledger_kwargs(tmp_path, device_run_history_rows=device_run_history_rows),
    )
    ledger = {r.folder_utc: r for r in result["attempt_ledger"]}
    assert ledger[not_analysed_folder.name].relaunch_of is None
    assert ledger[analysis_folder.name].relaunch_of == not_analysed_folder.name
    assert ledger[not_analysed_folder.name].session_day_outcome == "completed"
    assert ledger[analysis_folder.name].session_day_outcome == "completed"


def test_build_attempt_ledger_real_corpus_matches_expected_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ledger of the campaign has a unique key and no field left empty
    without a reason. It is built from the real registry, device run history
    and device console listing. The test does not read the raw `.h5`
    recordings, which stay read-only and outside the repository, so the
    `ManifestRow`s of the 26 analysis folders are given directly. Only
    `folder_utc`/`phase`/`phase_duration_s`/`tail_s` reach
    `_build_attempt_ledger` from them. The local `.h5` store of the 9
    non-analysis folders is rebuilt from the `note` of
    `session_registry.csv` (which files are present) and from
    `device_console_listing.csv` (the phase durations of the readable ones),
    so the G2-window-completeness branch of `_folder_termination_cause` runs
    on real numbers. The test checks the tally of termination causes, the
    `relaunch_of` of the two launches of 2026-05-04 and `n_h5_device`
    against the device console counts of the 9 non-analysis folders."""
    registry_rows = _read_registry(_REAL_REGISTRY)
    device_run_history_rows = _read_device_run_history(s01_extract._DEFAULT_DEVICE_RUN_HISTORY_PATH)
    n_h5_device_by_folder = _read_n_h5_device(
        s01_extract._DEFAULT_DEVICE_CONSOLE_LISTING_PATH
    )

    analysis_rows = sorted((r for r in registry_rows if r.level == "analysis"), key=lambda r: r.folder_utc)
    assert len(analysis_rows) == 26
    corpus_rows = [
        ManifestRow(
            folder_utc=row.folder_utc, path=Path("placeholder.h5"), file_hash_sha256="0" * 64,
            level="analysis", measure_id=row.measure_id, phase=phase, phase_ordinal=phase_ordinal,
            session_order=session_order, physical_execution_id=None, retry_of=None,
            execution_identity_provenance="test", recording_duration_s=8100.0,
            phase_duration_s=2700.0, tail_s=None, termination={}, div=0,
            days_since_medium_change=0, days_since_medium_change_provenance="test",
            detector_version="test", analysis_code_hash="test",
            analysis_code_hash_source="content_sha256", git_commit=None, config_sha256="test",
            cl_sdk_version="test",
        )
        for session_order, row in enumerate(analysis_rows)
        for phase_ordinal, phase in enumerate(("G1", "REST", "G2"))
    ]
    timeout_s_by_measure_id = {row.measure_id: 9000.0 for row in analysis_rows}

    # The 9 non-analysis folders' real local .h5 store: (session_index,
    # duration_s) per readable file, from session_registry.csv's own
    # note (file counts) and device_console_listing.csv's
    # "phase_durations" (real durations, minutes -> s,
    # exact for every value here since each has one decimal minute digit).
    not_analysed_h5_specs: dict[str, list[tuple[int, int]]] = {
        "2026-04-22_08-51-51.041+00-00": [(0, 1504)],
        "2026-04-24_08-29-43.714+00-00": [(0, 3312), (1, 2796), (2, 2886)],
        "2026-04-26_17-15-32.177+00-00": [(0, 2700), (1, 4680), (2, 1614)],
        "2026-04-29_09-24-15.886+00-00": [],
        "2026-04-30_10-49-29.703+00-00": [(0, 2712), (1, 2706), (2, 3576)],
        "2026-05-01_16-52-05.477+00-00": [(0, 4482), (1, 2712), (2, 1800)],
        "2026-05-01_22-03-43.540+00-00": [(0, 2712), (1, 2730), (2, 3552)],
        "2026-05-02_07-05-50.711+00-00": [(0, 6666), (1, 2700), (2, 1428)],
        "2026-05-04_17-59-37.103+00-00": [(0, 2718), (1, 2700), (2, 5376)],
    }
    assert set(not_analysed_h5_specs) == {
        r.folder_utc for r in registry_rows if r.level in ("not_analysed", "extension")
    }

    h5_root = tmp_path / "h5_root"
    h5_root.mkdir()
    duration_and_index_by_path: dict[Path, tuple[int, int]] = {}
    for folder_utc, phase_specs in not_analysed_h5_specs.items():
        if not phase_specs:
            continue
        folder = h5_root / folder_utc
        folder.mkdir()
        for session_index, duration_s in phase_specs:
            suffix = "rest" if session_index == 1 else "game"
            file_path = folder / f"ts{session_index + 1}_00000_{suffix}.h5"
            file_path.write_bytes(b"dummy")
            duration_and_index_by_path[file_path] = (session_index, duration_s)

    def fake_read_recording(path: Path):
        session_index, last_ts = duration_and_index_by_path[path]
        attrs = _fake_attrs(session_index=session_index)
        attrs["duration_frames"] = max(attrs["duration_frames"], last_ts)
        attrs["duration_seconds"] = float(attrs["duration_frames"]) / attrs["sampling_frequency"]
        ticks_raw = _fake_ticks_raw_ending_at(last_ts)
        return (
            _empty_raw_event_table(), _empty_raw_event_table(), ticks_raw, attrs,
            [(t, _FAKE_MOTOR_REGIONS_ENTRY) for t, _ in ticks_raw],
        )

    monkeypatch.setattr(s01_extract, "read_recording", fake_read_recording)

    design = yaml.safe_load(s01_extract._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    ledger = _build_attempt_ledger(
        corpus_rows, registry_rows, device_run_history_rows,
        h5_root=h5_root, expected_channels=_expected_channels(),
        analysis_window_s=2700.0, timeout_s_by_measure_id=timeout_s_by_measure_id,
        n_h5_device_by_folder=n_h5_device_by_folder,
        protocol_config_marker=design["corpus"]["protocol_config_marker"],
        device_records_read_utc=design["corpus"]["device_records_read_utc"],
    )

    by_folder = {r.folder_utc: r for r in ledger}
    assert len(ledger) == 35
    assert len(by_folder) == 35  # unique folder_utc key

    # The registry and the ledger hold the same 35 folders.
    assert set(by_folder) == {r.folder_utc for r in registry_rows}
    registry_all = s01_extract._build_registry_all(registry_rows, ledger)
    assert [r["folder_utc"] for r in registry_all] == sorted(by_folder)
    assert all(r["termination_cause"] == by_folder[r["folder_utc"]].termination_cause for r in registry_all)
    assert not any(r.session_day_outcome == "not_applicable" for r in ledger)

    assert Counter(r.termination_cause for r in ledger) == Counter({
        "completed_analysed": 26,
        "run_time_limit_G2_windows_complete": 4,
        "run_time_limit_G2_incomplete": 3,
        "recording_error_end_G1": 2,
    })

    # 2026-05-04: pong_026 (00:28, completed) and the extension (17:59,
    # timed out) share a UTC calendar date but are distinct session-days,
    # and neither is the other's relaunch.
    assert by_folder["2026-05-04_00-28-02.871+00-00"].relaunch_of is None
    assert by_folder["2026-05-04_17-59-37.103+00-00"].relaunch_of is None
    assert by_folder["2026-05-04_00-28-02.871+00-00"].session_day_outcome == "completed"
    assert by_folder["2026-05-04_17-59-37.103+00-00"].session_day_outcome == "not_completed"
    # Only these two launches share a date across session-days, so only they
    # carry a note, each naming the other.
    assert {r.folder_utc: r.note for r in ledger if r.note} == {
        "2026-05-04_00-28-02.871+00-00": "shares its UTC calendar date with "
        "2026-05-04_17-59-37.103+00-00 but is a distinct session, not a retry.",
        "2026-05-04_17-59-37.103+00-00": "shares its UTC calendar date with "
        "2026-05-04_00-28-02.871+00-00 but is a distinct session, not a retry.",
    }

    # The launches that the two descriptive entry points of s01 read: the 7
    # stopped by the run-time limit, and the 5 of them on the session-days
    # not completed (24 and 26 April were relaunched and completed).
    ledger_rows = [
        {"folder_utc": r.folder_utc, "termination_cause": r.termination_cause,
         "session_day_outcome": r.session_day_outcome}
        for r in ledger
    ]
    assert s01_extract._time_limited_folders(ledger_rows) == [
        "2026-04-24_08-29-43.714+00-00", "2026-04-26_17-15-32.177+00-00",
        "2026-04-30_10-49-29.703+00-00", "2026-05-01_16-52-05.477+00-00",
        "2026-05-01_22-03-43.540+00-00", "2026-05-02_07-05-50.711+00-00",
        "2026-05-04_17-59-37.103+00-00",
    ]
    assert s01_extract._lock_characterisation_folders(ledger_rows) == [
        "2026-04-30_10-49-29.703+00-00", "2026-05-01_16-52-05.477+00-00",
        "2026-05-01_22-03-43.540+00-00", "2026-05-02_07-05-50.711+00-00",
        "2026-05-04_17-59-37.103+00-00",
    ]

    expected_n_h5_device = {
        "2026-04-22_08-51-51.041+00-00": 1, "2026-04-24_08-29-43.714+00-00": 3,
        "2026-04-26_17-15-32.177+00-00": 3, "2026-04-29_09-24-15.886+00-00": 0,
        "2026-04-30_10-49-29.703+00-00": 3, "2026-05-01_16-52-05.477+00-00": 3,
        "2026-05-01_22-03-43.540+00-00": 3, "2026-05-02_07-05-50.711+00-00": 3,
        "2026-05-04_17-59-37.103+00-00": 3,
    }
    for folder_utc, expected in expected_n_h5_device.items():
        assert by_folder[folder_utc].n_h5_device == expected
    for row in ledger:
        if row.folder_utc not in expected_n_h5_device:
            assert row.n_h5_device is None  # analysis: out of this table's scope

    # No field is empty without a documented reason: console_status/
    # termination_cause_source are only the pre-console-coverage variant
    # for pong_001-003 (predates device console history, 2026-04-02);
    # every other row's termination_cause is never empty.
    pre_console_source = "recording attributes (predates device console history, which starts 2026-04-02)"
    pre_console_folders = {r.folder_utc for r in ledger if r.console_status is None}
    assert len(pre_console_folders) == 3
    for row in ledger:
        assert row.termination_cause
        if row.folder_utc in pre_console_folders:
            assert row.termination_cause_source == pre_console_source
        else:
            assert row.console_status is not None
            assert row.termination_cause_source == (
                "device application manager (run history, error log, file listing) "
                "read 2026-09-02; recording attributes"
            )
