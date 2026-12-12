#!/bin/bash -l
# adaf_vs1 AD-B on H100 (2 nodes x 2 H100 = 4 GPUs, same global batch as the 1 x 4 MI300X chain), raced
# against the MI300X chain: whichever starts first trains; the other gives way. Runs AD-B's own checkout
# (git/adaf_rtma, not edited) and the same run dir, so the chains are interchangeable segment by segment.
#   sbatch --export=ALL,TWIN="28389485 28389486 28389487" experiments/adaf_vs1/ad_b_h100.sh   (then 2 more, afterany)
# Race rule, kept in $RUN/.platform (written by the first segment of either kind that we let train):
#   no file + first MI300X job still PENDING -> hold the MI300X chain, write "h100", train; after 30 min of
#     healthy training cancel the MI300X chain; if training dies before that, release it and remove the file.
#   no file + first MI300X job already started -> write "mi300x"; this and later H100 segments exit 0.
#   "h100" -> resume and train; "mi300x" -> exit 0.
#SBATCH --account=gpu-ai4wp
#SBATCH --qos=gpu
#SBATCH --partition=u1-h100
#SBATCH -J adaf_vs1_adb_h100
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adb_h100_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/adb_h100_%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=260G   # C6 profile: 106 GB per GPU process with 6 workers, 2 processes per node
#SBATCH --exclude=u22g08,u22g09,u22g10,u23g01
#SBATCH -t 11:00:00
set -eo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma
RUN=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/ad_b
PLAT=$RUN/.platform
: "${TWIN:?set TWIN to the MI300X chain job ids}"
TWIN_FIRST=${TWIN%% *}
mkdir -p "$RUN"
echo "host: $(hostname)  start: $(date)  twin: $TWIN"

claimed=0
if [ ! -f "$PLAT" ]; then
  st=$(sacct -j "$TWIN_FIRST" -X -n --format=State | head -1 | awk '{print $1}')
  if [ "$st" = PENDING ]; then
    scontrol hold $TWIN || true
    st=$(sacct -j "$TWIN_FIRST" -X -n --format=State | head -1 | awk '{print $1}')
    if [ "$st" = PENDING ]; then echo h100 > "$PLAT"; claimed=1
    else scontrol release $TWIN || true; echo mi300x > "$PLAT"; fi
  else
    echo mi300x > "$PLAT"
  fi
fi
if [ "$(cat "$PLAT")" != h100 ]; then
  others=$(squeue -u "$USER" -n adaf_vs1_adb_h100 -h -o %i | grep -vx "$SLURM_JOB_ID" || true)
  [ -n "$others" ] && scancel $others
  echo "MI300X chain won the race ($TWIN_FIRST); H100 segment $SLURM_JOB_ID exits, cancelled: ${others:-none}"; exit 0
fi
echo "H100 chain is training (claimed now: $claimed)"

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
echo "code: $(git rev-parse --short HEAD)  nodes: $SLURM_NODELIST"
RESUME=(); [ -f "$RUN/ckpt.tar" ] && RESUME=(--resuming True --resume_checkpoint_path "$RUN/ckpt.tar") && echo "resuming from $RUN/ckpt.tar"
t0=$(date +%s)
srun --ntasks-per-node=1 --mpi=none --gres=gpu:h100:2 "$PYTHON" -m torch.distributed.run \
    --nnodes=2 --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" "$REPO/train_ges_goes.py" \
    --config_filepath ./config/params_lowres_ocelot3_2p5.yaml \
    --max_epochs 999 --num_data_workers 6 --target analysis_obs --log_level WARNING \
    --checkpoint_path "$RUN/ckpt.tar" --best_checkpoint_path "$RUN/best_ckpt.tar" "${RESUME[@]}" &
TRAIN=$!
if [ $claimed = 1 ]; then
  ( sleep 1800; kill -0 $TRAIN 2>/dev/null && scancel $TWIN && echo "30 min healthy: cancelled MI300X chain $TWIN" ) &
  WD=$!
fi
rc=0; wait $TRAIN || rc=$?
if [ $claimed = 1 ] && [ $(( $(date +%s) - t0 )) -lt 1800 ]; then
  kill $WD 2>/dev/null || true
  if [ $rc != 0 ]; then rm -f "$PLAT"; scontrol release $TWIN || true; echo "failed early (rc $rc): released MI300X chain"; fi
fi
srun --ntasks-per-node=1 --mpi=none rm -rf "$TRITON_PTXAS_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" || true
echo "runTime=$(( $(date +%s) - t0 ))s rc=$rc"
exit $rc
