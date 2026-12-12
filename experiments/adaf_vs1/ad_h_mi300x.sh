#!/bin/bash -l
# adaf_vs1 AD-H: AD-B plus upstream's EXP hold-out recipe (random 5-30% of stations, centered 64-192 px
# blocks with prob 0.3, held-out loss weight 0.3). Runs from the frozen worktree adaf_rtma-adh. Settings as AD-B (1 x 4 MI300X, 6 workers/GPU). Chain of 11 h jobs
# (afterany), ≈33 h in all like a vs8 run; each job resumes from $RUN/ckpt.tar if it exists.
#SBATCH --account=gpu-emc-ai
#SBATCH --qos=gpuwf
#SBATCH --partition=u1-mi300x
#SBATCH -J adaf_vs1_adh
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:mi300x:4
#SBATCH --mem=450G   # C6 profile: 106 GB per GPU process with 6 workers
#SBATCH -t 11:00:00
set -eo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma-adh
RUN=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/ad_h
mkdir -p "$RUN"
cd "$REPO"
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/etc/profile.d/conda.sh
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/envs/rocm_adaf_venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
PYTHON="$(command -v python)"; ENV_BIN="$(dirname "$PYTHON")"
export MASTER_ADDR=$(hostname) MASTER_PORT=$((10000 + SLURM_JOB_ID % 20000))
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID} TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
# Triton's ld.lld on node-local disk: exec'ing it off Lustre from concurrent compile workers gives
# "Text file busy" (job 28344760), the ROCm twin of the ptxas staging in the H100 scripts.
LLD_DIR=/tmp/lld_${SLURM_JOB_ID}; mkdir -p "$LLD_DIR"
export TRITON_HIP_LLD_PATH=$LLD_DIR/ld.lld   # must be named ld.lld: lld picks its mode from argv[0]
cp -f "$(python -c 'import triton, os; print(os.path.join(os.path.dirname(triton.__file__), "backends/amd/llvm/bin/ld.lld"))')" "$TRITON_HIP_LLD_PATH"
chmod 755 "$TRITON_HIP_LLD_PATH"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"; trap 'rm -rf "$LLD_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"' EXIT
echo "code: $(git rev-parse --short HEAD)  host: $(hostname)  start: $(date)"
RESUME=(); [ -f "$RUN/ckpt.tar" ] && RESUME=(--resuming True --resume_checkpoint_path "$RUN/ckpt.tar") && echo "resuming from $RUN/ckpt.tar"
t0=$(date +%s)
srun --ntasks-per-node=1 --mpi=none --gres=gpu:mi300x:4 "$PYTHON" -m torch.distributed.run \
    --nnodes=1 --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" "$REPO/train_ges_goes.py" \
    --config_filepath ./config/params_lowres_ocelot3_2p5.yaml \
    --max_epochs 999 --num_data_workers 6 --target analysis_obs --log_level WARNING \
    --hold_out_ratio_min 0.05 --hold_out_ratio_max 0.30 --hold_out_block_prob 0.3 --station_blocking_type centered \
    --heldout_loss_weight 0.3 \
    --checkpoint_path "$RUN/ckpt.tar" --best_checkpoint_path "$RUN/best_ckpt.tar" "${RESUME[@]}"
echo "runTime=$(( $(date +%s) - t0 ))s"
