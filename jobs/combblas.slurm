#!/bin/bash
#SBATCH --job-name=whimp-combblas
#SBATCH --partition=large
#SBATCH --account=csc331
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/combblas-%j.log
#
# Distributed exact reference: CombBLAS SpGEMM with pruning below tau. CombBLAS needs a
# square number of ranks, so use 36 ranks on one 44-core node and 81 on two.
# Runs tau {0.5, 0.7, 0.9} (the exact cost hardly depends on tau); the tau = 0.5 output is
# checked to equal the serial exact answer, then all pair files are deleted.
# Usage (from simple/):
#   sbatch --nodes=1 --ntasks=36 --mem=170G --time=01:00:00 jobs/combblas.slurm
#   sbatch --nodes=2 --ntasks=81 --mem=170G --time=01:00:00 jobs/combblas.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load compilers/gcc/14.3.0
module load mpi/openmpi/5.0.10
export TMPDIR=/tmp OMP_NUM_THREADS=1
N=$SLURM_JOB_NUM_NODES; P=${RANKS:-$SLURM_NTASKS}   # RANKS: a square number <= the allocation
OUT=results/combblas
mkdir -p "$OUT"
for D in ${DATASETS:-amazon livejournal}; do
    [[ -s ../data/$D.mtx ]] || scripts/to_mtx.sh ../data/$D.txt
    for TAU in 0.5 0.7 0.9; do
        PREFIX=$OUT/$D-n$N-p$P-t$TAU
        if grep -q '^peak_mb_max_rank' $PREFIX.log 2>/dev/null; then echo "skip $PREFIX"; continue; fi
        mpirun --map-by core --bind-to core -n $P ./bin/exact_combblas ../data/$D.mtx $TAU $PREFIX ${PHASES:-1} \
            > $PREFIX.log 2>&1 || { echo "FAILED $PREFIX"; tail -5 $PREFIX.log; rm -f $PREFIX.rank*.txt; continue; }
        if [[ $TAU == 0.5 ]]; then
            python3 tests/compare.py results/ref/$D-exact.txt $PREFIX --equal > $PREFIX.compare || true
            cat $PREFIX.compare
        fi
        rm -f $PREFIX.rank*.txt
        echo "$(basename $PREFIX): $(grep -E '^(pairs|seconds|spgemm_seconds|peak_mb_max_rank) ' $PREFIX.log | tr '\n' ' ')"
    done
done
