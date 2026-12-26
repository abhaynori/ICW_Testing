#!/bin/bash
#SBATCH --account=sewoong
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --job-name=icw_fresh
#SBATCH --array=0-1%2
#SBATCH --output=fresh-%A_%a.log

set -euo pipefail
PROJECT=/gscratch/sewoong/anori/ICW_Testing
RUN=$PWD
cd "$PROJECT"
source /gscratch/sewoong/anori/miniconda3/etc/profile.d/conda.sh
conda activate base

export PYTHONPATH="$RUN:$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export RUN_CACHE_BASE=/gscratch/sewoong/anori/icw_cache
export NLTK_DATA="$RUN_CACHE_BASE/nltk_data" MPLCONFIGDIR="$RUN_CACHE_BASE/mpl"
export XDG_CACHE_HOME="$RUN_CACHE_BASE/xdg" HF_HOME="$RUN_CACHE_BASE/hf"
export TRANSFORMERS_CACHE="$RUN_CACHE_BASE/hf/transformers" TORCH_HOME="$RUN_CACHE_BASE/torch"
export TMPDIR="$RUN_CACHE_BASE/tmp" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=5
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

umask 077
(cd "$RUN" && sha256sum --check code.sha256 --quiet)
seeds=(42 137)
arms=(dual graded direct high low partial binary)
idx=${SLURM_ARRAY_TASK_ID:?}
((idx>=0 && idx<14)) || exit 2
seed=${seeds[$((idx/7))]}
arm=${arms[$((idx%7))]}
test ! -e "$RUN/$seed/$arm"
python -B -u "$RUN/fresh_train.py" "$RUN" "$PROJECT" "$seed" "$arm"
python -B -u "$RUN/fresh_score.py" "$RUN" "$seed" "$arm"
test -s "$RUN/$seed/$arm/screen.json"
