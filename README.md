# All-pairs cosine similarity with MPI wedge sampling (WHIMP)

Find every pair of vertices u < v with cos(u,v) = |N(u) ∩ N(v)| / sqrt(d_u d_v) >= tau.
Datasets: Amazon, LiveJournal and Friendster from SNAP.

Three WHIMP methods, each one MPI program:

| program | method |
|---|---|
| `bin/whimp_wedge` | wedge counting: sample wedges, output the pairs whose estimate count / s >= tau |
| `bin/whimp_budget` | wedge budget: sample wedges, keep the global top-B pairs by count, recompute their cosine exactly |
| `bin/whimp_paper` | the WHIMP paper (Sharma, Seshadhri, Goel, WWW 2017): wedge sampling with a SimHash filter at sampling time |

Reference answers, used to score the three methods:

| program | what | parallel |
|---|---|---|
| `bin/exact` | serial wedge enumeration (the exact answer) | no |
| `bin/exact_graphblas` | SuiteSparse:GraphBLAS SpGEMM, PLUS_PAIR, triu + scale + select inside GraphBLAS | OpenMP, 1 node |
| `bin/exact_sample` | the paper's ground truth: exact partners of 1000 sampled vertices per degree bucket | OpenMP, 1 node |
| `bin/eval_sample` | the paper's metric on those vertices: per-vertex min(precision, recall) | serial |
| `bin/cap_degree` | the paper's degree cap applied to an input file | serial |

Every `whimp_*` program is one `main` with numbered steps (read, Bcast, distribute, sample,
merge, select, write, summary), so each MPI call can be followed in place. The layout is a
command-line argument, so 3 programs x 2 layouts give 6 setups.

The results are in `EXPERIMENTS_REPORT.md`.

## Files

```
src/common.h/.cpp        serial building blocks, no MPI: graph, partition, pairs, fetched rows,
                         SimHash, wedge and path sampling, output
src/mpi_common.h/.cpp    small MPI helpers: displacements, pair_type, scatter_rows (MPI_Send /
                         MPI_Recv: no int displacements), fetch_rows, fetch_signatures,
                         print_sum / print_max / print_value / print_memory
src/whimp_wedge.cpp      wedge counting
src/whimp_budget.cpp     wedge budget (MPI_Allreduce MAX + SUM histogram + MPI_Exscan)
src/whimp_paper.cpp      SimHash filter; partitioned: fetch_signatures of my rows' neighbours
                         in batches (the paper's sketch shuffle); broadcast: MPI_Allgatherv
src/exact.cpp            serial exact answer
src/exact_graphblas.cpp  multithreaded exact answer (GraphBLAS)
src/exact_sample.cpp     stratified-sample exact answers + graph facts (max degree, imbalance)
src/eval_sample.cpp      per-vertex min(precision, recall) per degree bucket
src/cap_degree.cpp       remove the edges of vertices with degree > cap
prepare.py               SNAP edge list -> input format (Amazon, LiveJournal)
prepare_big.cpp          the same, fast, for Friendster
tests/                   unit tests (test_serial.cpp), MPI test suite (run_tests.sh),
                         brute_force.py, compare.py, check_unbiased.py, make_graphs.py
jobs/                    reference.slurm, sample.slurm, whimp.slurm, paper.slurm, scale.slurm,
                         build_test.sh
scripts/breakdown.py     logs -> results/breakdown.csv (time per phase, memory, accuracy)
```

## Data

The job scripts read `../data/DATASET.txt` (a `data` folder next to this one). Download the
SNAP files and convert them:

```
mkdir -p ../data && cd ../data
wget https://snap.stanford.edu/data/bigdata/communities/com-amazon.ungraph.txt.gz
wget https://snap.stanford.edu/data/bigdata/communities/com-lj.ungraph.txt.gz
wget https://snap.stanford.edu/data/bigdata/communities/com-friendster.ungraph.txt.gz
python3 ../simple/prepare.py com-amazon.ungraph.txt.gz amazon.txt
python3 ../simple/prepare.py com-lj.ungraph.txt.gz livejournal.txt
g++ -O3 -fopenmp -o prepare_big ../simple/prepare_big.cpp
./prepare_big com-friendster.ungraph.txt.gz friendster.txt      # about 8 minutes, 57 GB
```
Format: first line `n m`, then m lines `u v` with 0 <= u < v < n, each undirected edge once.

## Build and test (on a compute node: gcc 14.3 needs the compute-node glibc)

```
module load compilers/gcc/14.3.0 mpi/openmpi/5.0.10
make all graphblas                     # BIN=bin-dev builds elsewhere
srun -p small -A csc331 -N1 -n1 -c9 --mem=16G --time=00:50:00 tests/run_tests.sh
```
GraphBLAS 10.5 is in `~/opt/graphblas` (`conda create -p $HOME/opt/graphblas graphblas=10.5`);
without it, `make all` still builds everything except `exact_graphblas`, and the tests skip
it. The suite checks: exact == brute force == GraphBLAS (also pairs exactly at tau);
whimp_budget with an unlimited budget == exact for 1..6 ranks and both layouts; whimp_budget
checks exactly B pairs; the count estimate is unbiased; SimHash accuracy; same seed ->
identical files; whimp_paper partitioned with many signature batches == one batch, and its
estimates == broadcast's; exact_sample == exact on the sampled vertices; cap_degree keeps
exactly the right edges.

## Run

```
whimp_wedge   graph tau s layout output_prefix [seed]
whimp_budget  graph tau s layout output_prefix budget [seed]
whimp_paper   graph tau s layout output_prefix bits [seed [sigma [sketch_mb]]]
              bits: multiple of 64; sigma: filter threshold (default tau; the theorem uses
              tau/2); sketch_mb: partitioned only, signature memory per batch (default 1024)
  s       expected count of a pair with cosine 1 (E[count] = s cos, estimate = count / s)
  layout  broadcast | partitioned
mpirun -n 44 ./bin/whimp_budget ../data/livejournal.txt 0.5 10 broadcast out/lj 25000000
```
Output: `PREFIX.rankR.txt` lines `u v value` (exact cosine for whimp_budget, estimate
otherwise); rank 0 prints the summary as `name value` lines (timers, counts, peak memory).

## The two layouts

Every rank owns a block of contiguous vertices with about equal sampling weight.

| layout | graph on each rank | sampling | merge | communication |
|---|---|---|---|---|
| broadcast | whole graph | paths u -> w -> v (v > u) from own rows u | none | MPI_Bcast of the graph |
| partitioned | own block of rows | wedges u - w - v at own centers w | MPI_Alltoallv to the owner of u | pair counts, plus row fetch for the budget check |

Path sampling: from row u pick w with probability L_w(>u) / sum, then v > u in row w with
probability q_v / L_w(>u) (q = 1/sqrt(deg)); row u draws s * R_u samples, so
E[count(u,v)] = s cos(u,v) and every pair is made on the rank that owns u. Wedge sampling:
center w gets (s/2) L_w^2 samples, two neighbours drawn with probability q / L_w; a pair can
come from a center on any rank, so the counts must be merged.

Load balance (measured from the data, `partition_by_weight` rule): path weights stay within
1% of perfect up to 704 ranks; the wedge weights of the partitioned layout are dominated by
one LiveJournal hub (3.5% of all weight), so its busiest rank does 1.7x the average on 44
ranks and 24x on 704.

## Copying the paper

`whimp_paper` with the partitioned layout follows the paper: wedges sampled at each rank's own
centers; the signatures each center needs (its neighbours', since both endpoints of a wedge
are neighbours of the center) fetched from their owners; the filter applied at sampling time;
each pair sent once to the owner of u and deduplicated, carrying its Hamming distance; output
value = SimHash estimate; Gaussian random hyperplanes. Remaining differences: MPI on p ranks
instead of MapReduce with one reducer per vertex; s counts unordered pairs (the paper's
s = 150 is our s = 300); no degree cap by default (`cap_degree` makes a capped input file).
Signatures are fetched in batches of rows (`sketch_mb`), so 8192 bits fit any graph.

The paper's benchmark (`jobs/paper.slurm`): 8192 bits, s = 300, sigma = tau, tau in
{0.2, 0.4, 0.6}; accuracy = per-vertex min(precision, recall) on 1000 sampled vertices per
degree bucket [10^i, 10^(i+1)) (`jobs/sample.slurm` once per dataset, then `eval_sample` per
run). This works on Friendster, where the full exact answer is too expensive to use for
every run.

Measured graph facts (imbalance = heaviest rank's L_w^2 / average):

| graph | max degree | partitioned imbalance, 44 / 88 / 176 / 704 ranks |
|---|---|---|
| Amazon | 549 | 2.45 / 3.89 / 6.75 / 26.1 |
| LiveJournal | 14,815 | 1.71 / 3.41 / 6.82 / 24.4 |
| LiveJournal, cap 10K (2 vertices, 0.08% of edges removed) | 9,442 | 1.05 / 1.30 / 2.60 / 8.1 |
| Friendster (65.6M vertices, 1.81B edges) | 5,214 | 1.00 / 1.00 / 1.00 / 1.05 |

## Jobs (DEAC, partition `large`, 44 ranks per node; run from this folder)

```
sbatch --constraint=skylake jobs/reference.slurm        # serial exact once, GraphBLAS thread sweep
sbatch --constraint=skylake --mem=60G --time=00:30:00 jobs/sample.slurm livejournal       # paper ground truth
CAP=10000 sbatch --constraint=skylake --mem=60G --time=00:30:00 jobs/sample.slurm livejournal
sbatch --constraint=skylake --nodes=N --ntasks-per-node=44 --mem=170G --time=04:00:00 jobs/whimp.slurm livejournal main
sbatch --constraint=skylake --nodes=2 --ntasks-per-node=44 --mem=170G --time=04:00:00 jobs/paper.slurm livejournal "paper cap ours ablation"
sbatch --constraint=skylake --nodes=4 --ntasks-per-node=44 --mem=170G --time=04:00:00 jobs/paper.slurm friendster "big bigpaper"
DATASETS=friendster STEPS=graphblas THREADS=44 sbatch --constraint=skylake --mem=170G --time=12:00:00 jobs/reference.slurm
sbatch --constraint=skylake --nodes=4 --ntasks-per-node=44 --mem=170G --time=12:00:00 jobs/scale.slurm   # everything at 4 nodes
python3 scripts/breakdown.py                            # needs pandas
```
`whimp.slurm` groups: main (tau x s x layout x program), bits (SimHash bits), phases (time
breakdown). `paper.slurm` groups: paper, ablation, ours, cap, big, bigpaper (see the comments
at the top of the script). Finished runs are skipped, so a job can be resubmitted.

On Friendster only the partitioned layout fits (a full copy is 14.5 GB per rank), and only
`whimp_paper` and `whimp_wedge` at s = 1 were run: wedge counting at larger s and wedge
budget must hold every sampled pair until the merge, which does not fit in 4 nodes
(see `EXPERIMENTS_REPORT.md`, Experiment 9). The exact answer is computed once at tau = 0.5
and filtered for higher tau (`tests/compare.py --tau`).

Logs and results (`logs/`, `results/`) are not in the repository; the numbers are in
`EXPERIMENTS_REPORT.md`.

## Limitations (kept simple on purpose)

- Rank 0 reads the text graph and computes the partition weights serially (`read_seconds`;
  Friendster: about 4 minutes and 29 GB).
- One MPI rank per core, no threads inside WHIMP.
- Comparisons with exact use the time after reading (`seconds - read_seconds`), as the
  exact programs time only the computation.
