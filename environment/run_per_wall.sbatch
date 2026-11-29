#!/bin/bash
# Per-wall ground truth + the wall table, on MIT Engaging, in the same
# container as run_on_engaging.sbatch. Outputs go to results_perwall/.
#
#   cd environment && mkdir -p results_perwall
#   QUICK=1 sbatch run_per_wall.sbatch     # smoke test: 2 mazes
#   sbatch run_per_wall.sbatch             # wall table + all mazes

#SBATCH --job-name=perwall
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --exclude=node1305
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results_perwall/slurm-%j.out

set -euo pipefail
if ! command -v apptainer >/dev/null; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    set +u; module load apptainer; set -u
fi
CONTAINER=${CONTAINER:-/orcd/scratch/orcd/011/hglin/containers/python312}
cd "${SLURM_SUBMIT_DIR:-.}"
export DRAKE_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKERS=${SLURM_CPUS_PER_TASK:-6}
run() { apptainer exec "$CONTAINER" .venv/bin/python -u "$@" 2>&1 \
            | grep --line-buffered -v "Allocating contexts"; }

echo "node $(hostname), $(date)"
if [ -n "${QUICK:-}" ]; then
    [ -f results_perwall/regrasp_mazes_quick.csv ] || run run_per_wall_experiment.py --quick --workers 2
    run wall_table.py --workers 2 --rows 8 16 --out results_perwall/wall_table_quick.npz
    run wall_predictor.py --workers 2 --table results_perwall/wall_table_quick.npz
else
    [ -f results_perwall/wall_table.npz ] || run wall_table.py --workers "$WORKERS"
    [ -f results_perwall/regrasp_mazes.csv ] || run run_per_wall_experiment.py --workers "$WORKERS"
    run wall_predictor.py --workers "$WORKERS"
    run evaluate_alternate1.py --workers "$WORKERS"
fi
echo "done $(date)"
