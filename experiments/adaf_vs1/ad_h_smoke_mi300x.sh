#!/bin/bash -l
# adaf_vs1 AD-H smoke: AD0 setup with the EXP hold-out recipe and held-out loss (1 MI300X, 1 epoch of 2 days of 2023),
# from the frozen worktree adaf_rtma-adh. The AD-H chain waits on it (afterok).
#SBATCH --account=gpu-emc-ai
#SBATCH --qos=gpuwf
#SBATCH --partition=u1-mi300x
#SBATCH -J adaf_vs1_adh_smoke
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_smoke_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adh_smoke_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12   # 24 could not fit: the free MI300X GPUs sat on a node with only 16 free CPUs
#SBATCH --gres=gpu:mi300x:1
#SBATCH --mem=200G
#SBATCH -t 00:40:00
set -eo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma-adh
RUN=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/ad_h_smoke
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
t0=$(date +%s)
srun --ntasks-per-node=1 --mpi=none --gres=gpu:mi300x:1 "$PYTHON" -m torch.distributed.run \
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
