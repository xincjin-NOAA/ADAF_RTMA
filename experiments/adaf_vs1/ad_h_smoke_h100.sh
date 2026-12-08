#!/bin/bash -l
# adaf_vs1 AD-H smoke on 1 H100: AD0 setup with the EXP hold-out recipe and held-out loss (1 epoch of 2 days of
# 2023), from the frozen worktree adaf_rtma-adh. H100 copy of adaf_rtma-adh/experiments/adaf_vs1/ad_h_smoke_mi300x.sh
# (moved 2026-12-08, MI300X queue blocked). The AD-H chain waits on it (afterok).
#SBATCH --account=gpu-ai4wp
#SBATCH --qos=gpu
#SBATCH --partition=u1-h100
#SBATCH -J adaf_vs1_adh_smoke_h100
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_smoke_h100_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_smoke_h100_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --exclude=u22g08,u22g09,u22g10,u23g01
#SBATCH -t 00:40:00
set -eo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma-adh
RUN=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/ad_h_smoke
mkdir -p "$RUN"
cd "$REPO"
module load python
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/etc/profile.d/conda.sh
conda activate test_adaf_rtma
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
PYTHON="$(command -v python)"; ENV_BIN="$(dirname "$PYTHON")"
export MASTER_ADDR=$(hostname) MASTER_PORT=$((10000 + SLURM_JOB_ID % 20000))
export TRITON_PTXAS_PATH=/tmp/ptxas_${SLURM_JOB_ID} TRITON_PTXAS_BLACKWELL_PATH=/tmp/ptxas_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID} TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
cp -f "$ENV_BIN/ptxas" "$TRITON_PTXAS_PATH" && chmod 755 "$TRITON_PTXAS_PATH"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "$TRITON_PTXAS_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"' EXIT
echo "code: $(git rev-parse --short HEAD)  host: $(hostname)  start: $(date)"
t0=$(date +%s)
srun --ntasks-per-node=1 --mpi=none --gres=gpu:h100:1 "$PYTHON" -m torch.distributed.run \
    --nnodes=1 --nproc_per_node=1 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" "$REPO/train_ges_goes.py" \
    --config_filepath ./config/params_lowres_ocelot3_2p5.yaml \
    --max_epochs 1 --valid_frequency 1 --train_sample_fraction 1.0 --valid_sample_fraction 1.0 --num_data_workers ${NW:-6} \
    --ocelot3_train_start_date 2023-01-01 --ocelot3_train_end_date 2023-01-02 \
    --ocelot3_valid_start_date 2024-01-01 --ocelot3_valid_end_date 2024-01-01 \
    --hold_out_ratio_min 0.05 --hold_out_ratio_max 0.30 --hold_out_block_prob 0.3 --station_blocking_type centered \
    --heldout_loss_weight 0.3 \
    --target analysis_obs --log_level WARNING \
    --checkpoint_path "$RUN/ckpt.tar" --best_checkpoint_path "$RUN/best_ckpt.tar"
echo "runTime=$(( $(date +%s) - t0 ))s"
