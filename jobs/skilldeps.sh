#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=26G
#SBATCH --time=00:24:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
source env/activate.sh
date -u
hostname
D=$(mktemp -d "${TMPDIR:-/tmp}/buildskill.$SLURM_JOB_ID.XXXX")
trap 'rm -rf -- "$D"' EXIT
python3 -V
cmake --version |head -1
export TMPDIR="$D" PYTHONPATH="$D/local:$PYTHONPATH" PIP_NO_INDEX=1
sha256sum -c env/skillwheels.txt
for src in .bench/agentsrc/*.tar.gz;do tar xzf "$src" -C "$D";done
sed -i "s/multiprocessing.cpu_count()/int('$SLURM_CPUS_PER_TASK')/" "$D"/fast_downward*/build.py
mkdir -p "$D/wheels"
cp .bench/agentwheels/*.whl "$D/wheels/"
mv "$D"/wheels/jericho-3.*.whl "$D/"
for p in "$D"/fast_downward* "$D"/jericho-*4.1.0;do python3 -m pip wheel --disable-pip-version-check --no-index --no-deps --no-build-isolation --wheel-dir "$D/wheels" "$p";done
python3 -m pip install --disable-pip-version-check --no-index --no-deps --no-compile --target "$D/local" "$D"/wheels/*.whl
cd "$D/local"
sha256sum ../wheels/* > "$RESEARCH_ROOT/logs/skill_dep_build${SLURM_JOB_ID}.txt"
tar cf "$RESEARCH_ROOT/.bench/skills${SLURM_JOB_ID}.tar" .
python3 -c "import textworld,fast_downward,scienceworld,alfworld;from alfworld.agents.utils.misc import Demangler; print('ok')"
date -u
