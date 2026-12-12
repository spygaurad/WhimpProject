#!/bin/bash
#SBATCH --job-name=whimp
#SBATCH --partition=large
#SBATCH --account=csc331
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/whimp-%j.log
#
# WHIMP runs only (exact references: jobs/reference.slurm, run once).
# One dataset per job, one rank per core. Groups of runs (2nd argument, default "main";
# several allowed in quotes, e.g. "main bits"):
#   main  : tau {0.5, 0.7, 0.9} x s {S_LIST} x layout {broadcast, partitioned, hybrid}
#           x program {whimp_wedge, whimp_budget, whimp_paper (256 bits)}
#   bits  : whimp_paper, tau 0.7, s 20, broadcast, bits {64, 128, 256, 512, 1024}
#   phases: tau 0.5, s 40, every program x layout (time breakdown; REPS=2)
# whimp_budget checks BUDGET_X times as many pairs as the exact answer has at that tau.
# Every run is compared with the exact answer right away (PREFIX.recall) and its pair
# files are deleted (logs are kept). Finished runs are skipped, so a job can be resubmitted.
#
# Usage (from simple/):
#   sbatch --constraint=skylake --nodes=1 --ntasks-per-node=44 --mem=32G  --time=01:00:00 jobs/whimp.slurm amazon main
#   sbatch --constraint=skylake --nodes=1 --ntasks-per-node=44 --mem=170G --time=04:00:00 jobs/whimp.slurm livejournal main
# Environment: S_LIST (default "10 40"), BUDGET_X (default 2.5), REPS (default 1).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load compilers/gcc/14.3.0
module load mpi/openmpi/5.0.10
export TMPDIR=/tmp OMP_NUM_THREADS=1
D=${1:?dataset: amazon or livejournal}
GROUP=${2:-main}
S_LIST=${S_LIST:-"10 40"}; BUDGET_X=${BUDGET_X:-2.5}; REPS=${REPS:-1}
N=$SLURM_JOB_NUM_NODES; P=$SLURM_NTASKS
OUT=results/runs
REF=results/ref/$D-exact.txt
mkdir -p "$OUT"
[[ -s $REF ]] || { echo "missing $REF: run jobs/reference.slurm"; exit 1; }
echo "dataset $D  group $GROUP  nodes $N  ranks $P  mem/node ${SLURM_MEM_PER_NODE:-?}MB"
mpirun --map-by core --bind-to core -n $P hostname | sort | uniq -c

# Number of exact pairs with cos >= tau (the reference was computed at tau = 0.5).
exact_count() { awk -v t=$1 '$3 >= t { c++ } END { print c + 0 }' $REF; }

# run PROGRAM LAYOUT_OR_MERGE TAU S [PARAM]   (argument order of the whimp_* programs)
run() {
    local PROG=$1 HOW=$2 TAU=$3 S=$4 PARAM=${5:-}
    for ((REP = 1; REP <= REPS; REP++)); do
        local PREFIX=$OUT/$D-n$N-p$P-$PROG-$HOW-t$TAU-s$S-k${PARAM:-0}-r$REP
        if grep -q '^peak_mb_max_node' $PREFIX.log 2>/dev/null && [[ -s $PREFIX.recall ]]; then
            echo "skip $(basename $PREFIX) (done)"; continue
        fi
        if ! mpirun --map-by core --bind-to core -n $P ./bin/whimp_$PROG ../data/$D.txt $TAU $S $HOW $PREFIX \
                $PARAM $((12345 + REP)) > $PREFIX.log 2>&1; then
            echo "FAILED $(basename $PREFIX) (see $PREFIX.log)"; rm -f $PREFIX.rank*.txt; continue
        fi
        python3 tests/compare.py $REF $PREFIX --tau $TAU --report > $PREFIX.recall || true
        rm -f $PREFIX.rank*.txt
        printf '%-72s %s | %s\n' "$(basename $PREFIX)" \
            "$(grep -E '^(seconds|peak_mb_max_node) ' $PREFIX.log | tr '\n' ' ')" \
            "$(awk '{print "recall", $8, "precision", $10}' $PREFIX.recall)"
    done
}

budget() { python3 -c "print(max(1000, int($BUDGET_X * $(exact_count $1))))"; }

for G in $GROUP; do
case $G in
main)
    for TAU in 0.5 0.7 0.9; do
        B=$(budget $TAU)
        for S in $S_LIST; do
            for LAYOUT in broadcast partitioned hybrid; do
                run wedge $LAYOUT $TAU $S
                run budget $LAYOUT $TAU $S $B
                run paper $LAYOUT $TAU $S 256
            done
        done
    done ;;
phases)
    # Where the time goes: one setting (tau 0.5, s 40) for every program and layout.
    # Use REPS=2 to rerun next to finished r1 runs (logs then also hold the mean over
    # ranks of every timer, "..._seconds_mean").
    B=$(budget 0.5)
    for LAYOUT in broadcast partitioned hybrid; do
        run wedge $LAYOUT 0.5 40; run budget $LAYOUT 0.5 40 $B; run paper $LAYOUT 0.5 40 256
    done ;;
bits)
    for BITS in 64 128 256 512 1024; do run paper broadcast 0.7 20 $BITS; done ;;
*) echo "unknown group $G"; exit 1 ;;
esac
done
