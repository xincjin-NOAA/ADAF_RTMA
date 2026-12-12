#!/bin/bash -l
# adaf_vs1 AD-H on H100: AD-B plus upstream's EXP hold-out recipe (random 5-30% of stations, centered 64-192 px
# blocks with prob 0.3, held-out loss weight 0.3). 2 nodes x 2 H100 = 4 GPUs, the same global batch as the
# 1 x 4 MI300X script (adaf_rtma-adh/experiments/adaf_vs1/ad_h_mi300x.sh), moved 2026-12-08 (MI300X queue blocked);
# setup as ad_b_h100.sh (running fine). Runs the frozen worktree adaf_rtma-adh. Chain of 11 h jobs (afterany);
# each job resumes from $RUN/ckpt.tar if it exists.
#SBATCH --account=gpu-ai4wp
#SBATCH --qos=gpu
#SBATCH --partition=u1-h100
#SBATCH -J adaf_vs1_adh_h100
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_h100_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_h100_%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=260G   # C6 profile: 106 GB per GPU process with 6 workers, 2 processes per node
#SBATCH --exclude=u22g08,u22g09,u22g10,u23g01
#SBATCH -t 11:00:00
set -eo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma-adh
RUN=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/ad_h
mkdir -p "$RUN"
cd "$REPO"
module load python
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/etc/profile.d/conda.sh
conda activate test_adaf_rtma
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
PYTHON="$(command -v python)"; ENV_BIN="$(dirname "$PYTHON")"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=$((10000 + SLURM_JOB_ID % 20000))
# ptxas on node-local disk on every node (ETXTBSY off Lustre with concurrent compile workers)
export TRITON_PTXAS_PATH=/tmp/ptxas_${SLURM_JOB_ID} TRITON_PTXAS_BLACKWELL_PATH=/tmp/ptxas_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID} TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
srun --ntasks-per-node=1 --mpi=none bash -c "cp -f '$ENV_BIN/ptxas' '$TRITON_PTXAS_PATH' && chmod 755 '$TRITON_PTXAS_PATH' \
  && mkdir -p '$TRITON_CACHE_DIR' '$TORCHINDUCTOR_CACHE_DIR'"
echo "code: $(git rev-parse --short HEAD)  nodes: $SLURM_NODELIST  start: $(date)"
RESUME=(); [ -f "$RUN/ckpt.tar" ] && RESUME=(--resuming True --resume_checkpoint_path "$RUN/ckpt.tar") && echo "resuming from $RUN/ckpt.tar"
t0=$(date +%s)
rc=0
srun --ntasks-per-node=1 --mpi=none --gres=gpu:h100:2 "$PYTHON" -m torch.distributed.run \
    --nnodes=2 --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" "$REPO/train_ges_goes.py" \
    --config_filepath ./config/params_lowres_ocelot3_2p5.yaml \
    --max_epochs 999 --num_data_workers 6 --target analysis_obs --log_level WARNING \
    --hold_out_ratio_min 0.05 --hold_out_ratio_max 0.30 --hold_out_block_prob 0.3 --station_blocking_type centered \
    --heldout_loss_weight 0.3 \
    --checkpoint_path "$RUN/ckpt.tar" --best_checkpoint_path "$RUN/best_ckpt.tar" "${RESUME[@]}" || rc=$?
srun --ntasks-per-node=1 --mpi=none rm -rf "$TRITON_PTXAS_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" || true
echo "runTime=$(( $(date +%s) - t0 ))s rc=$rc"
exit $rc
