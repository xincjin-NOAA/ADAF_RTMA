#!/bin/bash -l
# adaf_vs1 C2/C3 check on real 2p5 bins (CPU): obs - background vs GSI omb, per variable and wind frame.
#SBATCH --account=da-cpu
#SBATCH --partition=u1-compute
#SBATCH -J adaf_vs1_obscheck
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1/logs/check_obs_space_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 00:40:00
set -eo pipefail
umask 027
cd /scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/envs/rocm_adaf_venv/bin/activate
export OMP_NUM_THREADS=8
echo "code: $(git rev-parse --short HEAD) (+ working tree)  host: $(hostname)"
python -u experiments/adaf_vs1/check_obs_space.py --bins 6 "$@" 2>&1 | grep -v "^\[QC\]\|WARNING" 
