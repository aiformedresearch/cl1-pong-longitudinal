#!/usr/bin/env bash
# Run the whole pipeline once, from a clean checkout of the release tag, and
# record its provenance.
#
# s03 and s04 append their rows to long.csv, so a full run starts from an
# empty cl1/output/: the script stops when cl1/output/ exists. README.md
# describes how to rerun s02-s09 alone on the deposited s01 tables.
#
# Usage: ./run_pipeline.sh
# Needs cl1/paths.local.yaml (not published; see cl1/paths.local.yaml.example)
# pointing at this machine's read-only .h5 recordings, and the five campaign
# files of record 2 copied in place (README.md, Campaign files).
#
# Writes cl1/output/: every table and figure, RUN_PROVENANCE.txt and
# pip_freeze.txt.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

if [ -d cl1/output ]; then
    echo "error: cl1/output/ already exists. Remove it first: the stages" >&2
    echo "append to long.csv, so a run never starts on a previous output." >&2
    exit 1
fi

if [ ! -f cl1/paths.local.yaml ]; then
    echo "error: cl1/paths.local.yaml is missing. Copy cl1/paths.local.yaml.example" >&2
    echo "and set h5_root for this machine before running." >&2
    exit 1
fi

for campaign_file in cl1/design.yaml cl1/qc_resolution.yaml session_registry.csv \
        device_run_history.csv device_console_listing.csv; do
    if [ ! -f "$campaign_file" ]; then
        echo "error: $campaign_file is missing. Copy the five campaign files of" >&2
        echo "record 2 in place first (README.md, Campaign files)." >&2
        exit 1
    fi
done

echo "== git state =="
git status --porcelain
if [ -n "$(git status --porcelain)" ]; then
    echo "error: the working tree is not clean. The run must start from a" >&2
    echo "clean checkout of the release tag." >&2
    exit 1
fi
git_commit="$(git rev-parse HEAD)"
git_tag="$(git describe --tags --exact-match 2>/dev/null || echo 'NOT ON A TAG')"
echo "commit: $git_commit"
echo "tag:    $git_tag"

# The run time of each command goes into RUN_PROVENANCE.txt.
stage_times="$(mktemp)"
trap 'rm -f "$stage_times"' EXIT

run_stage() {
    echo "== $* =="
    local start
    start=$(date +%s)
    python3 "$@"
    printf 'python %s\t%s\n' "$*" "$(( $(date +%s) - start ))" >> "$stage_times"
}

run_stage cl1/s01_extract.py
run_stage cl1/s01_extract.py --lock-characterisation
run_stage cl1/s02_behaviour.py
run_stage cl1/s03_qc.py
run_stage cl1/s04_neural.py
run_stage cl1/s05_stats.py
run_stage cl1/s07_paddle_diagnostics.py
run_stage cl1/s08_discussion_descriptives.py
run_stage cl1/s09_posthoc.py
run_stage cl1/s06_figs.py
run_stage cl1/s01_extract.py --time-limited-launches

echo "== writing cl1/output/RUN_PROVENANCE.txt and cl1/output/pip_freeze.txt =="
python3 -m pip freeze > cl1/output/pip_freeze.txt
python3 - "$git_commit" "$git_tag" "$stage_times" <<'PYEOF'
import importlib.metadata
import os
import platform
import sys
import tomllib
from pathlib import Path

import pandas as pd

git_commit, git_tag, stage_times_path = sys.argv[1], sys.argv[2], sys.argv[3]
manifest = pd.read_parquet("cl1/output/manifest.parquet")
identity = manifest[["analysis_code_hash", "config_sha256", "cl_sdk_version", "git_commit"]].drop_duplicates()
if len(identity) != 1:
    raise SystemExit(f"manifest.parquet rows disagree on the run identity:\n{identity}")
row = identity.iloc[0]
if row["git_commit"] != git_commit:
    raise SystemExit(f"manifest.parquet git_commit {row['git_commit']} is not HEAD {git_commit}")
package_version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
pinned = [line.split("==")[0] for line in Path("requirements.txt").read_text().splitlines()
          if line and not line.startswith("#")]
versions = "\n".join(f"  {name}=={importlib.metadata.version(name)}" for name in pinned)
stage_times = [line.split("\t") for line in Path(stage_times_path).read_text().splitlines()]
width = max(len(command) for command, _ in stage_times)
run_times = "\n".join(f"  {command:<{width}}  {seconds:>6} s" for command, seconds in stage_times)
cpu_model = platform.processor() or "unknown"
cpuinfo = Path("/proc/cpuinfo")
if cpuinfo.exists():
    names = [line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")]
    cpu_model = names[0] if names else cpu_model
ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3

out = Path("cl1/output/RUN_PROVENANCE.txt")
out.write_text(
    f"CL1 pipeline run - provenance (package version {package_version})\n\n"
    f"Tag:                {git_tag}\n"
    f"git_commit:         {git_commit}\n"
    f"analysis_code_hash: {row['analysis_code_hash']}\n"
    f"config_sha256:      {row['config_sha256']}\n"
    f"cl_sdk_version:     {row['cl_sdk_version']}\n"
    f"Python:             {platform.python_version()}\n"
    f"OS:                 {platform.platform()}\n"
    f"Machine:            {cpu_model}, {os.cpu_count()} logical CPUs, {ram_gb:.0f} GB RAM\n"
    f"Recordings hashed:  {len(manifest)} .h5 files (file_hash_sha256 in manifest.parquet)\n\n"
    "Pinned dependencies (requirements.txt), as installed:\n"
    f"{versions}\n\n"
    "Full environment: pip_freeze.txt\n\n"
    "Command sequence (run_pipeline.sh) and run time of each command:\n"
    f"{run_times}\n",
    encoding="utf-8",
)
print(f"wrote {out}")
PYEOF

echo
echo "Next step: python3 -m pytest cl1/tests -q"
