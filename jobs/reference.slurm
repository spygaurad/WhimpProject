#!/bin/bash
#SBATCH --job-name=whimp-ref
#SBATCH --partition=large
#SBATCH --account=csc331
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=44
#SBATCH --exclusive
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/reference-%j.log
#
# Single-node exact references at tau = 0.5 (outputs are filtered for higher tau):
#   serial wedge enumeration    computed ONCE per dataset (skipped if results/ref has it)
#   GraphBLAS SpGEMM            thread sweep THREADS; output of the largest run is
#                               checked to equal the serial answer
# Peak memory (LiveJournal, old GraphBLAS code, 32 threads): 18.9 GB, hence --mem=48G.
# Both programs print "wedges" (sum of d_w^2, the work of A*A) first, then "progress" lines
# (fraction of that work done, seconds, pairs so far) to the log every 1%.
# Usage (from simple/): sbatch jobs/reference.slurm        FORCE=1 recomputes serial exact
#   Friendster, the two programs as separate jobs (serial takes hours on one core):
#   DATASETS=friendster STEPS=serial    sbatch --constraint=skylake --mem=60G  --time=24:00:00 jobs/reference.slurm
#   DATASETS=friendster STEPS=graphblas THREADS=44 sbatch --constraint=skylake --mem=170G --time=12:00:00 jobs/reference.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load compilers/gcc/14.3.0
export TMPDIR=/tmp
THREADS=${THREADS:-"1 2 4 8 16 32 44"}
STEPS=${STEPS:-"serial graphblas"}
OUT=results/ref
mkdir -p "$OUT"
for D in ${DATASETS:-amazon livejournal}; do
    if [[ $STEPS != *serial* ]]; then
        echo "== $D serial exact: not in STEPS"
    elif [[ -z ${FORCE:-} ]] && grep -q "^pairs" $OUT/$D-exact.log 2>/dev/null; then
        echo "== $D serial exact: exists, skipped"
    else
        echo "== $D serial exact"
        /usr/bin/time -f 'peak_kb %M' ./bin/exact ../data/$D.txt 0.5 $OUT/$D-exact.txt 2>&1 | tee $OUT/$D-exact.log
    fi
    [[ $STEPS == *graphblas* ]] || continue
    for T in $THREADS; do
        echo "== $D graphblas, $T threads"
        OMP_NUM_THREADS=$T /usr/bin/time -f 'peak_kb %M' ./bin/exact_graphblas ../data/$D.txt 0.5 $T 20000 \
            $OUT/$D-graphblas.txt 2>&1 | tee $OUT/$D-graphblas-t$T.log
    done
    if grep -q "^pairs" $OUT/$D-exact.log 2>/dev/null; then     # serial answer finished
        python3 tests/compare.py $OUT/$D-exact.txt $OUT/$D-graphblas.txt --equal | tee $OUT/$D-compare.log
    fi
done
