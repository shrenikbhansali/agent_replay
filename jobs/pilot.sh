#!/usr/bin/env bash
#SBATCH --job-name=ed-pilot
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/pilot-%j.log
set -euo pipefail
source env/activate.sh
export LOCAL_MODEL="$RESEARCH_ROOT/models/smol360"
export PYTHONUNBUFFERED=1
hostname; date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd ../autoresearch
python3 -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
python3 -m pip freeze --disable-pip-version-check > "$RESEARCH_ROOT/env/pilot-$SLURM_JOB_ID.freeze"
python3 -m optional.model --model "$LOCAL_MODEL" --out runs/pilot_preflight_$SLURM_JOB_ID --seconds 300 --warm 0 --depths 0 1 --workflows 2
python3 -m optional.sweep --execute --model "$LOCAL_MODEL" --out runs/pilot_$SLURM_JOB_ID --seconds 1200 --seeds 11 --targets qk
date -u
