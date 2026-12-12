#!/bin/bash -l
# adaf_vs1 C4: URMA 2.5 km _cv03wf test output (predict_urma_cv03.py) on 1 MI300X.
# sbatch --export=ALL,RUN=ad_b,CKPT=<path>[,CONFIG=...][,LIMIT=8][,REPO=...] experiments/adaf_vs1/test_cv03wf_mi300x.sh
#SBATCH --account=gpu-emc-ai
#SBATCH --qos=gpuwf
#SBATCH --partition=u1-mi300x
#SBATCH -J adaf_vs1_test
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/test_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/test_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:mi300x:1
#SBATCH --mem=160G
#SBATCH -t 02:00:00
set -eo pipefail
umask 027
REPO=${REPO:-/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma-eval}
: "${RUN:?set RUN}" "${CKPT:?set CKPT}"
CONFIG=${CONFIG:-./config/params_lowres_ocelot3_2p5.yaml}
cd "$REPO"
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/etc/profile.d/conda.sh
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/envs/rocm_adaf_venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "code: $(git rev-parse --short HEAD)  host: $(hostname)  start: $(date)  run: $RUN  ckpt: $CKPT"
t0=$(date +%s)
python predict_urma_cv03.py --config_filepath "$CONFIG" --checkpoint "$CKPT" --run "$RUN" \
    ${LIMIT:+--limit $LIMIT} ${TAG:+--tag $TAG}
echo "runTime=$(( $(date +%s) - t0 ))s"
