#!/bin/bash
#SBATCH --job-name=whimp-paper
#SBATCH --partition=large
#SBATCH --account=csc331
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/paper-%j.log
#
# The WHIMP paper's benchmark (section 7-8), with its accuracy measure: every run is scored on
# the stratified vertex sample of jobs/sample.slurm (1000 vertices per degree bucket) as
# per-vertex min(precision, recall) (bin/eval_sample -> PREFIX.eval). Pair files are deleted.
# The paper's configuration: whimp_paper, partitioned layout (wedges at centers, sketch
# shuffle, dedup), 8192 bits, s = 300 (= the paper's s = 150, which counts ordered pairs),
# sigma = tau, tau in {0.2, 0.4, 0.6}.
# Groups (2nd argument, several allowed in quotes):
#   paper    : the paper's configuration at tau 0.2, 0.4, 0.6
#   ablation : tau 0.4: bits 256 / 1024 / 4096; s = 40; sigma = tau/2 (the theorem's choice)
#   ours     : tau 0.4: our setups on the same metric (whimp_paper broadcast/hybrid 256 bits,
#              whimp_wedge and whimp_budget broadcast, s 40)
#   cap      : the paper's configuration at tau 0.4 on the graph capped at degree 10K
#              (needs: CAP=10000 sbatch jobs/sample.slurm DATASET)
#   big      : for graphs where only the partitioned layout fits (Friendster): whimp_paper
#              1024 bits s 40 at tau 0.4 and 0.6; whimp_wedge s 1; whimp_paper 8192 bits s 40;
#   bigpaper : the paper's configuration (8192 bits, s 300, tau 0.4) on a big graph
# Usage (from simple/):
#   sbatch --constraint=skylake --nodes=2 --ntasks-per-node=44 --mem=170G --time=04:00:00 jobs/paper.slurm livejournal paper
#   sbatch --constraint=skylake --nodes=4 --ntasks-per-node=44 --mem=170G --time=04:00:00 jobs/paper.slurm friendster "big bigpaper"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load compilers/gcc/14.3.0
module load mpi/openmpi/5.0.10
export TMPDIR=/tmp OMP_NUM_THREADS=1
D=${1:?dataset}
RUN_GROUPS=${2:-paper}                      # one group or several: "paper ablation ours cap"
N=$SLURM_JOB_NUM_NODES; P=$SLURM_NTASKS
OUT=results/paper
mkdir -p "$OUT"
echo "dataset $D  groups $RUN_GROUPS  nodes $N  ranks $P  mem/node ${SLURM_MEM_PER_NODE:-?}MB"

# run GRAPH PROGRAM LAYOUT TAU S [PARAM [SIGMA [SKETCH_MB]]]   (GRAPH: dataset name, maybe capped)
run() {
    local G=$1 PROG=$2 LAYOUT=$3 TAU=$4 S=$5 PARAM=${6:-} SIGMA=${7:-} SKETCH=${8:-}
    local PREFIX=$OUT/$G-n$N-p$P-$PROG-$LAYOUT-t$TAU-s$S-k${PARAM:-0}-g${SIGMA:-$TAU}-r1
    local TRUTH=results/sample/$G
    [[ -s $TRUTH.sample.txt ]] || { echo "missing $TRUTH.sample.txt: run jobs/sample.slurm"; return; }
    if grep -q '^peak_mb_max_node' $PREFIX.log 2>/dev/null && [[ -s $PREFIX.eval ]]; then
        echo "skip $(basename $PREFIX) (done)"; return
    fi
    local ARGS="$PARAM 12346"
    [[ -n $SIGMA ]] && ARGS="$ARGS $SIGMA"
    [[ -n $SKETCH ]] && ARGS="$ARGS $SKETCH"
    if ! mpirun --map-by core --bind-to core -n $P ./bin/whimp_$PROG ../data/$G.txt $TAU $S $LAYOUT $PREFIX \
            $ARGS > $PREFIX.log 2>&1; then
        echo "FAILED $(basename $PREFIX)"; tail -3 $PREFIX.log; rm -f $PREFIX.rank*.txt; return
    fi
    ./bin/eval_sample $TRUTH $TAU $PREFIX $PREFIX.vertices.csv > $PREFIX.eval
    if [[ -s results/ref/$G-exact.txt ]] && python3 -c "import sys; sys.exit(0 if $TAU >= 0.5 else 1)"; then
        python3 tests/compare.py results/ref/$G-exact.txt $PREFIX --tau $TAU --report > $PREFIX.recall || true
    fi
    rm -f $PREFIX.rank*.txt
    printf '%-78s %s | %s\n' "$(basename $PREFIX)" \
        "$(grep -E '^(seconds|sampling_seconds|signature_seconds|pairs|peak_mb_max_node) ' $PREFIX.log | tr '\n' ' ')" \
        "$(grep -E '^(all_mean_min|all_frac_min_ge_0.8|sample_precision|sample_recall) ' $PREFIX.eval | tr '\n' ' ')"
}

for GROUP in $RUN_GROUPS; do
case $GROUP in
paper)
    for TAU in 0.4 0.6 0.2; do run $D paper partitioned $TAU 300 8192; done ;;
ablation)
    for BITS in 256 1024 4096; do run $D paper partitioned 0.4 300 $BITS; done
    run $D paper partitioned 0.4 40 8192
    run $D paper partitioned 0.4 300 8192 0.2 ;;
ours)
    run $D paper broadcast 0.4 40 256
    run $D paper hybrid 0.4 40 256
    run $D paper partitioned 0.4 40 256
    run $D wedge broadcast 0.4 40
    FOUND=$(awk '$1 == "pairs" { print $2 }' $OUT/$D-n$N-p$P-paper-partitioned-t0.4-s300-k8192-g0.4-r1.log 2>/dev/null || true)
    if [[ -n $FOUND ]]; then run $D budget broadcast 0.4 40 $(python3 -c "print(int(2.5 * $FOUND))")
    else echo "budget skipped: run group paper first (B = 2.5 x its pair count at tau 0.4)"; fi ;;
cap)
    run $D-cap10000 paper partitioned 0.4 300 8192 ;;
big)
    # Friendster facts (results/sample/friendster.log): max degree 5214 (a 10K cap removes
    # nothing), partitioned imbalance 1.001 at 176 ranks, Z = 8.8e9, so s = 40 draws 1.8e11
    # samples. Count-based selection must keep every sampled pair (about 1e11 distinct at
    # s = 40), which does not fit: whimp_budget is left out and whimp_wedge runs at s = 1 only,
    # to show the shuffle volume that the paper's filter avoids. sketch_mb 512 keeps the
    # signature batches small (rank 0 also holds the 29 GB graph while it reads).
    run $D paper partitioned 0.4 40 1024 0.4 512
    run $D paper partitioned 0.6 40 1024 0.6 512
    run $D wedge partitioned 0.4 1
    run $D paper partitioned 0.4 40 8192 0.4 512 ;;
bigpaper)
    # The paper's configuration on a big graph: 8192 bits, s = 300 (about 1.5e10 samples per
    # rank on 2 Friendster nodes, 2.5 hours; on 4 nodes about 75 minutes).
    run $D paper partitioned 0.4 300 8192 0.4 512 ;;
*) echo "unknown group $GROUP"; exit 1 ;;
esac
done
