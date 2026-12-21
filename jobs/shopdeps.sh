#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:16:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 027
D=$(mktemp -d "${TMPDIR:-/tmp}/shopinstall.$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf -- "$D"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$D" PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
date -u; hostname; python3 -V
mkdir -p .bench/shop
python3 -m pip download --only-binary=:all: --dest "$D/whl" --retries 2 \
  "spacy==3.3.0" "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/en_core_web_sm-3.3.0-py3-none-any.whl" \
  'rich==12.4.4' 'numpy==1.24.4' 'click==8.1.7' 'thefuzz==0.19.0' 'tantivy==0.24.0' 'ijson==3.3.0' 'setuptools==68.2.2' 'orjson==3.10.15'
(cd "$D/whl" && sha256sum *.whl) > "env/shop-$SLURM_JOB_ID.wheels"
python3 -m pip install --no-index --no-compile --no-deps --target "$D/env" "$D"/whl/*.whl
PYTHONPATH="$D/env" python3 -S - <<'PY'
import spacy,tantivy,ijson,orjson,rich
from thefuzz import fuzz
print(spacy.__version__,tantivy.__version__,ijson.__version__,fuzz.token_set_ratio("hot coffee","coffee"))
nlp=spacy.load("en_core_web_sm")
print([(t.text,t.pos_)for t in nlp("Turquoise cotton night shirt")])
PY
tar -C "$D/env" -cf ".bench/shop/runtime$SLURM_JOB_ID.tar" .
sha256sum ".bench/shop/runtime$SLURM_JOB_ID.tar" | tee "env/shop-$SLURM_JOB_ID.sha256"
date -u
