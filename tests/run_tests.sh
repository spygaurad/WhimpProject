#!/bin/bash
# Correctness test suite. Build first (make && make graphblas), then from simple/ on a compute node:
#   srun -p small -N1 -n1 -c8 --mem=8G --time=00:30:00 tests/run_tests.sh
# On a laptop / one core: MPIEXEC="mpirun --oversubscribe" tests/run_tests.sh
#
#  1. serial unit tests (graph, pairs, partition, simhash, wedge and path sampling, layouts)
#  2. exact == brute force (Python sets) == GraphBLAS on small graphs, pairs exactly at tau
#  3. whimp_budget with a huge budget and s finds exactly the exact answer,
#     for 1..6 ranks and every layout (broadcast, partitioned, hybrid)
#  4. whimp_budget with budget 2000 checks exactly 2000 pairs and reports no false pair
#  5. whimp_wedge: the estimate count / s is unbiased over all true pairs (z-score)
#  6. whimp_paper: every estimate is >= tau; with 1024 bits recall and precision are high
#  7. same seed -> byte-identical files: broadcast == hybrid (path sampling) for every program
#  8. whimp_paper partitioned: fetching only the neighbours' signatures in many small batches
#     gives the same file as one batch, and the same estimates as broadcast (all signatures)
#  9. exact_sample == exact on the sampled vertices; eval_sample scores the exact answer 1;
#     cap_degree removes exactly the edges of vertices above the cap
set -euo pipefail
cd "$(dirname "$0")/.."
MPIEXEC=${MPIEXEC:-"mpirun --oversubscribe"}
BIN=${BIN:-bin}                      # BIN=bin-dev tests binaries built with make BIN=bin-dev
export TMPDIR=${TMPDIR:-/tmp}
export OMP_NUM_THREADS=1
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
TAU=0.3

pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; exit 1; }
run() {  # run RANKS PROGRAM ARGS... : mpirun one WHIMP program, log to the prefix (5th program argument)
    local ranks=$1 prog=$2; shift 2
    $MPIEXEC -n "$ranks" ./$BIN/whimp_$prog "$@" > "${5}.log" 2>&1 || { cat "${5}.log"; fail "whimp_$prog crashed: $*"; }
}
field() { grep "^$1 " "$2.log" | cut -d' ' -f2; }        # field NAME PREFIX
metric() { echo "$2" | tr ' ' '\n' | grep -A1 "^$1$" | tail -1; }   # metric NAME COMPARE_OUTPUT

for b in $BIN/exact_sample $BIN/eval_sample $BIN/cap_degree $BIN/test_serial $BIN/exact $BIN/whimp_wedge $BIN/whimp_budget $BIN/whimp_paper; do
    [[ -x $b ]] || fail "$b missing: run make first"
done

echo "== 1. serial unit tests"
./$BIN/test_serial && pass "unit tests" || fail "unit tests"

echo "== 2. exact references"
python3 tests/make_graphs.py "$WORK"
SMALL="toy skew path empty random_small"
for G in $SMALL community; do
    ./$BIN/exact "$WORK/$G.txt" $TAU "$WORK/$G.exact" > /dev/null
    python3 tests/brute_force.py "$WORK/$G.txt" $TAU "$WORK/$G.brute"
    python3 tests/compare.py "$WORK/$G.brute" "$WORK/$G.exact" --equal > /dev/null \
        && pass "exact == brute force   ($G)" || fail "exact != brute force ($G)"
    if [[ -x $BIN/exact_graphblas ]]; then
        ./$BIN/exact_graphblas "$WORK/$G.txt" $TAU 2 7 "$WORK/$G.gb" > /dev/null   # 7-row blocks: many blocks
        python3 tests/compare.py "$WORK/$G.exact" "$WORK/$G.gb" --equal > /dev/null \
            && pass "exact == GraphBLAS     ($G)" || fail "exact != GraphBLAS ($G)"
    fi
done
[[ -x $BIN/exact_graphblas ]] || echo "SKIP  GraphBLAS ($BIN/exact_graphblas not built)"
# Pairs exactly at tau: in a 5-cycle every pair at distance 2 has cos = 1/sqrt(2*2) = 0.5.
printf '5 5\n0 1\n1 2\n2 3\n3 4\n4 0\n' > "$WORK/cycle5.txt"
./$BIN/exact "$WORK/cycle5.txt" 0.5 "$WORK/cycle5.exact" > /dev/null
[[ $(wc -l < "$WORK/cycle5.exact") == 5 ]] || fail "exact: 5-cycle should give 5 pairs at tau 0.5"
if [[ -x $BIN/exact_graphblas ]]; then
    ./$BIN/exact_graphblas "$WORK/cycle5.txt" 0.5 1 2 "$WORK/cycle5.gb" > /dev/null
    python3 tests/compare.py "$WORK/cycle5.exact" "$WORK/cycle5.gb" --equal > /dev/null \
        && pass "pairs exactly at tau kept (GraphBLAS)" || fail "GraphBLAS drops pairs exactly at tau"
fi

echo "== 3. whimp_budget, unlimited budget, s = 3000: equals the exact answer"
mkdir -p "$WORK/out"
for G in $SMALL; do
    for P in 1 2 3 4 6; do
        for LAYOUT in broadcast partitioned hybrid; do
            PREFIX="$WORK/out/$G-$P-$LAYOUT"
            run $P budget "$WORK/$G.txt" $TAU 3000 $LAYOUT "$PREFIX" 1e12
            python3 tests/compare.py "$WORK/$G.exact" "$PREFIX" --equal > /dev/null \
                || { python3 tests/compare.py "$WORK/$G.exact" "$PREFIX" || true; fail "$G p=$P $LAYOUT"; }
        done
    done
    pass "all ranks and layouts equal exact ($G)"
done

echo "== 4. whimp_budget, budget 2000: checks exactly 2000 pairs, no false positives"
for LAYOUT in broadcast partitioned hybrid; do
    PREFIX="$WORK/out/community-budget-$LAYOUT"
    run 4 budget "$WORK/community.txt" $TAU 5 $LAYOUT "$PREFIX" 2000
    [[ $(field checked "$PREFIX") == 2000 ]] || fail "checked $(field checked "$PREFIX") pairs, not 2000 ($LAYOUT)"
    python3 tests/compare.py "$WORK/community.exact" "$PREFIX" --subset > /dev/null \
        && pass "budget respected, subset of exact ($LAYOUT)" || fail "budget false positives ($LAYOUT)"
done

echo "== 5. whimp_wedge: unbiased estimate (path sampling: broadcast/hybrid, wedge sampling: partitioned)"
for LAYOUT in broadcast partitioned hybrid; do
    PREFIX="$WORK/out/community-wedge-$LAYOUT"
    run 4 wedge "$WORK/community.txt" 0.000001 20 $LAYOUT "$PREFIX"
    python3 tests/check_unbiased.py "$WORK/community.exact" "$PREFIX" \
        && pass "wedge estimate unbiased ($LAYOUT)" || fail "wedge estimate biased ($LAYOUT)"
done

echo "== 6. whimp_paper (SimHash)"
for LAYOUT in broadcast partitioned hybrid; do
    PREFIX="$WORK/out/community-paper-$LAYOUT"
    run 4 paper "$WORK/community.txt" $TAU 3000 $LAYOUT "$PREFIX" 1024
    awk -v t=$TAU '$3 < t { bad = 1 } END { exit bad }' "$PREFIX".rank*.txt || fail "SimHash estimate below tau"
    OUT=$(python3 tests/compare.py "$WORK/community.exact" "$PREFIX" --report)
    echo "      $OUT"
    python3 -c "import sys; sys.exit(0 if $(metric recall "$OUT") > 0.85 and $(metric precision "$OUT") > 0.8 else 1)" \
        && pass "SimHash 1024 bits: recall > 0.85, precision > 0.8 ($LAYOUT)" || fail "SimHash accuracy too low ($LAYOUT)"
done

echo "== 7. same seed -> identical files"
same() {  # same P A B : rank files of runs A and B are byte-identical
    for ((R = 0; R < $1; R++)); do
        cmp -s "$WORK/out/same-$1-$2.rank$R.txt" "$WORK/out/same-$1-$3.rank$R.txt" \
            || fail "$2 differs from $3 (p=$1 rank $R)"
    done
}
G="$WORK/community.txt"
for P in 1 3 4 7; do
    for LAYOUT in broadcast hybrid partitioned; do
        run $P wedge $G $TAU 2 $LAYOUT "$WORK/out/same-$P-wedge-$LAYOUT" 9
        run $P budget $G $TAU 2 $LAYOUT "$WORK/out/same-$P-budget-$LAYOUT" 3000 9
        run $P paper $G $TAU 2 $LAYOUT "$WORK/out/same-$P-paper-$LAYOUT" 128 9
    done
    for PROG in wedge budget paper; do same $P $PROG-broadcast $PROG-hybrid; done
    pass "broadcast == hybrid (p=$P)"
done

echo "== 8. whimp_paper partitioned: neighbour signatures in batches"
G="$WORK/community.txt"
for P in 1 3 4; do
    run $P paper $G $TAU 50 partitioned "$WORK/out/sig-$P-one" 256 9 $TAU 1024
    run $P paper $G $TAU 50 partitioned "$WORK/out/sig-$P-many" 256 9 $TAU 0.002
    NB=$(field sketch_batches "$WORK/out/sig-$P-many")
    [[ ${NB:-0} -gt 5 ]] || { cat "$WORK/out/sig-$P-many.log"; fail "tiny sketch_mb did not make many batches ($NB)"; }
    for ((R = 0; R < P; R++)); do
        cmp -s "$WORK/out/sig-$P-one.rank$R.txt" "$WORK/out/sig-$P-many.rank$R.txt" || fail "batches change the output (p=$P)"
    done
    run $P paper $G $TAU 50 broadcast "$WORK/out/sig-$P-bc" 256 9
    python3 - "$WORK/out/sig-$P-one" "$WORK/out/sig-$P-bc" <<'PY' || fail "partitioned and broadcast estimates differ (p=$P)"
import glob, sys
def load(prefix):
    d = {}
    for f in glob.glob(prefix + '.rank*.txt'):
        for line in open(f):
            u, v, c = line.split(); d[(int(u), int(v))] = c
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
common = set(a) & set(b)
sys.exit(0 if len(common) > 100 and all(a[k] == b[k] for k in common) else 1)
PY
    pass "partitioned: many batches == one batch; estimates == broadcast (p=$P)"
done
run 4 paper $G $TAU 50 partitioned "$WORK/out/sig-sigma" 256 9 0.15
[[ $(cat "$WORK"/out/sig-sigma.rank*.txt | wc -l) -gt $(cat "$WORK"/out/sig-4-one.rank*.txt | wc -l) ]] \
    && awk '$3 < 0.15 { bad = 1 } END { exit bad }' "$WORK"/out/sig-sigma.rank*.txt \
    && pass "sigma = tau/2 keeps more pairs, all with estimate >= sigma" || fail "sigma filter"

echo "== 9. paper-style evaluation tools"
for G in community skew random_small; do
    OMP_NUM_THREADS=3 ./$BIN/exact_sample "$WORK/$G.txt" $TAU 100000 1 "$WORK/out/$G-s" > /dev/null
    python3 - "$WORK/$G.exact" "$WORK/out/$G-s" "$WORK/$G.txt" <<'PY' || fail "exact_sample != exact ($G)"
import sys
exact, prefix, graph = sys.argv[1:]
n = int(open(graph).readline().split()[0])
deg = [0] * n
for line in list(open(graph))[1:]:
    u, v = map(int, line.split()); deg[u] += 1; deg[v] += 1
sample = {int(l.split()[0]) for l in open(prefix + '.sample.txt')}
assert sample == {u for u in range(n) if deg[u] > 0}, 'with a huge per_bucket every non-isolated vertex is sampled'
want = set()
for line in open(exact):
    u, v, c = line.split(); u, v = int(u), int(v)
    want.add((u, v)); want.add((v, u))
got = {(int(l.split()[0]), int(l.split()[1])) for l in open(prefix + '.truth.txt')}
sys.exit(0 if got == want else 1)
PY
    OUT=$(./$BIN/eval_sample "$WORK/out/$G-s" $TAU "$WORK/$G.exact")
    echo "$OUT" | grep -q "^all_mean_min 1$" || { echo "$OUT"; fail "eval_sample does not score exact as 1 ($G)"; }
done
OMP_NUM_THREADS=2 ./$BIN/exact_sample "$WORK/community.txt" $TAU 5 7 "$WORK/out/strat" > /dev/null
python3 -c "
import collections, math, sys
deg = [int(l.split()[1]) for l in open('$WORK/out/strat.sample.txt')]
c = collections.Counter(int(math.log10(d) + 1e-12) for d in deg)
sys.exit(0 if c and max(c.values()) <= 5 else 1)" || fail "stratified sample has more than per_bucket vertices in a bucket"
pass "exact_sample == exact on sampled vertices; eval_sample(exact) = 1; at most per_bucket per bucket"
./$BIN/cap_degree "$WORK/community.txt" 6 "$WORK/capped.txt" > /dev/null
python3 - "$WORK/community.txt" "$WORK/capped.txt" <<'PY' || fail "cap_degree"
import sys
def edges(f):
    lines = open(f).read().split('\n')
    n, m = map(int, lines[0].split())
    e = {tuple(map(int, l.split())) for l in lines[1:] if l.strip()}
    assert len(e) == m
    return n, e
n, a = edges(sys.argv[1]); n2, b = edges(sys.argv[2])
deg = [0] * n
for u, v in a: deg[u] += 1; deg[v] += 1
want = {(u, v) for u, v in a if deg[u] <= 6 and deg[v] <= 6}
sys.exit(0 if n == n2 and b == want and len(want) < len(a) else 1)
PY
pass "cap_degree keeps exactly the edges between vertices of degree <= cap"

echo "ALL TESTS PASSED"
