#!/bin/bash
#SBATCH --job-name=whimp-scale
#SBATCH --partition=large
#SBATCH --account=csc331
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/scale-%j.log
#
# Every experiment at one node count, in ONE allocation (large allocations are hard to get,
# so the queue is waited for once). It runs the other job scripts inside this allocation:
#   whimp.slurm    amazon, livejournal: main bits             (results/runs)
#   paper.slurm    amazon: paper ablation ours; livejournal: paper cap ours ablation;
#                  friendster: big bigpaper                   (results/paper)
# Finished runs are skipped by each script, so the job can be resubmitted.
# Usage (from simple/):
#   sbatch --constraint=skylake --nodes=4 --ntasks-per-node=44 --mem=170G --time=12:00:00 jobs/scale.slurm
#   sbatch --constraint=skylake --nodes=8 --ntasks-per-node=44 --mem=170G --time=12:00:00 jobs/scale.slurm
set -uo pipefail                 # no -e: one failing step must not stop the others
cd "$SLURM_SUBMIT_DIR"
echo "nodes $SLURM_JOB_NUM_NODES  ranks $SLURM_NTASKS  start $(date)"
step() { echo; echo "######## $* ($(date +%T))"; "$@"; }

step bash jobs/whimp.slurm amazon "main bits"
step bash jobs/paper.slurm amazon "paper ablation ours"
step bash jobs/whimp.slurm livejournal "main bits"
step bash jobs/paper.slurm livejournal "paper cap ours ablation"
step bash jobs/paper.slurm friendster "big bigpaper"
echo "done $(date)"
