"""The input guards of the stages: every stage from s02 to s09 refuses to
compute on a `manifest.parquet` written by a different code tree or from a
different design.yaml, so that a partial rerun never produces output that
claims a provenance it does not have.

Each stage has its own copy of the two guards (a stage never imports
another stage). The code identity is the content sha256 of s0[1-9]_*.py,
sorted by name and normalised to LF, never a git commit, so that it can be
recomputed outside a checkout (an unpacked archive has no `.git`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

import cl1.s02_behaviour as s02_behaviour
import cl1.s03_qc as s03_qc
import cl1.s04_neural as s04_neural
import cl1.s05_stats as s05_stats
import cl1.s06_figs as s06_figs
import cl1.s07_paddle_diagnostics as s07_paddle_diagnostics
import cl1.s08_discussion_descriptives as s08_discussion_descriptives
import cl1.s09_posthoc as s09_posthoc

_MODULES = [
    s02_behaviour, s03_qc, s04_neural, s05_stats, s06_figs, s07_paddle_diagnostics,
    s08_discussion_descriptives, s09_posthoc,
]


def _real_content_hash() -> str:
    """The content hash every guard recomputes from the package's
    s0[1-9]_*.py files; all stages live in one directory, so the module
    used to resolve the glob does not matter."""
    script_paths = sorted(Path(s02_behaviour.__file__).resolve().parent.glob("s0[1-9]_*.py"))
    digest = hashlib.sha256()
    for path in script_paths:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    return digest.hexdigest()


def _real_config_sha256() -> str:
    """The design.yaml identity every
    `_assert_config_sha256_matches_running_design` recomputes: the raw
    bytes, with no line-ending normalisation, unlike analysis_code_hash."""
    return hashlib.sha256(s02_behaviour._DEFAULT_DESIGN_YAML_PATH.read_bytes()).hexdigest()


@pytest.mark.parametrize("module", _MODULES, ids=[m.__name__ for m in _MODULES])
def test_matching_config_sha256_passes_silently(module) -> None:
    """Every stage from s02 to s09 checks the manifest's `config_sha256`
    against the design.yaml on disk and stops on a mismatch."""
    manifest = pd.DataFrame({"config_sha256": [_real_config_sha256()] * 3})
    module._assert_config_sha256_matches_running_design(manifest)  # must not raise


@pytest.mark.parametrize("module", _MODULES, ids=[m.__name__ for m in _MODULES])
def test_stale_config_sha256_raises(module) -> None:
    manifest = pd.DataFrame({"config_sha256": ["f80e1a45stale"] * 3})
    with pytest.raises(RuntimeError, match="manifest produced from a different design.yaml"):
        module._assert_config_sha256_matches_running_design(manifest)


@pytest.mark.parametrize("module", _MODULES, ids=[m.__name__ for m in _MODULES])
def test_mixed_config_sha256_in_one_manifest_raises(module) -> None:
    """A manifest stitched together from runs against two different
    design.yaml versions stops the stage even when one of its hashes
    matches the one currently on disk."""
    manifest = pd.DataFrame({"config_sha256": [_real_config_sha256(), "f80e1a45stale"]})
    with pytest.raises(RuntimeError, match="manifest produced from a different design.yaml"):
        module._assert_config_sha256_matches_running_design(manifest)


@pytest.mark.parametrize("module", _MODULES, ids=[m.__name__ for m in _MODULES])
def test_matching_code_hash_passes_silently(module) -> None:
    manifest = pd.DataFrame({"analysis_code_hash": [_real_content_hash()] * 3})
    module._assert_manifest_matches_running_code(manifest)  # must not raise


@pytest.mark.parametrize("module", _MODULES, ids=[m.__name__ for m in _MODULES])
def test_stale_code_hash_raises_named_error(module) -> None:
    manifest = pd.DataFrame({"analysis_code_hash": ["f80e1a45stale"] * 3})
    with pytest.raises(RuntimeError, match="manifest produced by a different code tree: regenerate from s01"):
        module._assert_manifest_matches_running_code(manifest)


@pytest.mark.parametrize("module", _MODULES, ids=[m.__name__ for m in _MODULES])
def test_mixed_code_hashes_in_one_manifest_raises(module) -> None:
    """A manifest stitched together from two different runs (e.g. a
    partial rerun that only replaced some rows) stops the stage even when
    one of its hashes matches."""
    manifest = pd.DataFrame({"analysis_code_hash": [_real_content_hash(), "f80e1a45stale"]})
    with pytest.raises(RuntimeError, match="regenerate from s01"):
        module._assert_manifest_matches_running_code(manifest)


def test_s01_writes_the_hash_that_every_guard_recomputes() -> None:
    """s01 hashes the nine stage scripts, s01 to s09: a manifest written by
    s01 passes the guard of every later stage."""
    import cl1.s01_extract as s01_extract

    scripts = s01_extract._DEFAULT_ANALYSIS_SCRIPT_PATHS
    assert [p.name[:3] for p in scripts] == [f"s0{i}" for i in range(1, 10)]
    digest, _ = s01_extract._compute_analysis_code_hash(script_paths=scripts)
    manifest = pd.DataFrame({"analysis_code_hash": [digest] * 3})
    for module in _MODULES:
        module._assert_manifest_matches_running_code(manifest)  # must not raise
