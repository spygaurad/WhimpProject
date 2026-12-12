#!/bin/bash
#SBATCH --job-name=exact-sample
#SBATCH --partition=large
#SBATCH --account=csc331
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=44
#SBATCH --output=logs/sample-%j.log
#
# The paper's ground truth, computed once per dataset: exact partners (cos >= 0.2) of 1000
# sampled vertices per degree bucket [10^i, 10^(i+1)) (bin/exact_sample, OpenMP). Every WHIMP
# run is then scored on these vertices with bin/eval_sample at its own tau (>= 0.2).
# With CAP set, the graph is first capped (bin/cap_degree, the paper's 10K rule) into
# ../data/$D-cap$CAP.txt, and the sample is taken on the capped graph.
# Output: results/sample/$D[-capC].{sample,truth}.txt and .log (graph facts, imbalance).
# Usage (from simple/):
#   sbatch --constraint=skylake --mem=60G  --time=00:30:00 jobs/sample.slurm livejournal
#   CAP=10000 sbatch --constraint=skylake --mem=60G --time=00:30:00 jobs/sample.slurm livejournal
#   sbatch --constraint=skylake --mem=170G --time=01:00:00 jobs/sample.slurm friendster
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load compilers/gcc/14.3.0
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
D=${1:?dataset}
TAU_MIN=${TAU_MIN:-0.2}; PER_BUCKET=${PER_BUCKET:-1000}
mkdir -p results/sample
if [[ -n ${CAP:-} ]]; then
    [[ -s ../data/$D-cap$CAP.txt ]] || ./bin/cap_degree ../data/$D.txt $CAP ../data/$D-cap$CAP.txt | tee results/sample/$D-cap$CAP.cap.log
    D=$D-cap$CAP
fi
/usr/bin/time -v ./bin/exact_sample ../data/$D.txt $TAU_MIN $PER_BUCKET 2017 results/sample/$D 2> results/sample/$D.time \
    | tee results/sample/$D.log
grep -E "Elapsed|Maximum resident" results/sample/$D.time
