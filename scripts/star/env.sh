set -eu
umask 077
source /venv/main/bin/activate >/dev/null
export PYTHONPATH="$PWD/repo:$PWD/deps" TMPDIR="$PWD/ram/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/ram/tmp/mpl" TOKENIZERS_PARALLELISM=false WANDB_MODE=offline
export WANDB_CACHE_DIR="$PWD/ram/tmp/wb-cache" WANDB_CONFIG_DIR="$PWD/ram/tmp/wb-conf" PYTHONDONTWRITEBYTECODE=1
unset WANDB_API_KEY
mkdir -p ram/store/wandb ram/store/output ram/ckpt ram/tmp metrics
