#!/bin/bash -l
# adaf_vs1 C6 loader profile (CPU, one process).
#SBATCH --account=da-cpu
#SBATCH --partition=u1-compute
#SBATCH -J adaf_vs1_loadprof
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/profile_loader_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
set -eo pipefail
umask 027
cd /scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/envs/rocm_adaf_venv/bin/activate
export OMP_NUM_THREADS=8
echo "code: $(git rev-parse --short HEAD) (+ working tree)  host: $(hostname)"
OCELOT_LOG_LEVEL=ERROR python -u experiments/adaf_vs1/profile_loader.py "$@" 2>&1 | grep -v "^\[QC\]\| = "
