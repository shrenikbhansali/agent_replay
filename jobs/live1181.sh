#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
source env/activate.sh
unset PYTHONPATH
base="$RESEARCH_ROOT/.bench/ax1155"
local_env=$(mktemp -d "${TMPDIR:-/tmp}/appworld.${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$local_env"' EXIT
export APPWORLD_ROOT="$local_env/world" PYTHONUNBUFFERED=1
mkdir "$APPWORLD_ROOT"
export HOME="$local_env" XDG_CACHE_HOME="$local_env/.cache"
cd "$base"
sha256sum --quiet -c SHA256SUMS
python3 -m pip install --disable-pip-version-check --no-index --no-deps --no-compile --no-cache-dir --target="$local_env/lib" wheels/*.whl >"$local_env/install.log"
cd "$APPWORLD_ROOT"
export PYTHONPATH="$local_env/lib"
python3 "$RESEARCH_ROOT/src/live1181.py" "$@"
