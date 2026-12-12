# Parallel All-Pairs Similarity Search on Sparse Graphs: A WHIMP-Inspired Approach

This repository has the code for the final project report of the same name. Given an
undirected graph and a threshold tau, the programs find every pair of vertices u < v with
cosine similarity

    c(u,v) = |N(u) ∩ N(v)| / sqrt(d_u d_v) >= tau

The three similarity search methods use wedge sampling and run on many nodes with MPI:

| Method (report section 4) | Program | Source |
|---|---|---|
| Wedge counting | `whimp_wedge` | `src/whimp_wedge.cpp` |
| Counting with exact verification (budget) | `whimp_budget` | `src/whimp_budget.cpp` |
| SimHash filtering (WHIMP) | `whimp_paper` | `src/whimp_paper.cpp` |

Each program supports both graph layouts from report section 5:

- `broadcast`: every rank holds the whole graph.
- `partitioned`: every rank holds only its own block of rows.

Each program's `main` follows the numbered steps of the MPI diagrams in the report: read,
distribute, sample, merge, select, write.

## Repository layout

```
src/
  whimp_wedge.cpp       wedge counting
  whimp_budget.cpp      counting with exact verification (distributed top-B selection)
  whimp_paper.cpp       WHIMP: SimHash signatures, wedge sampling, filtering
  common.h, common.cpp  shared code without MPI: CSR graph, partitioning, sampling, SimHash
  mpi_common.h, .cpp    shared MPI code: row distribution, row and signature fetching
  exact.cpp             sequential exact search (the reference answer)
  exact_graphblas.cpp   exact search as a sparse matrix product, multithreaded (GraphBLAS)
  exact_combblas.cpp    exact search as a distributed sparse matrix product (CombBLAS)
  whimp_tree_merge.cpp  partitioned counting with all-to-all or tree merge (report section 5)
  pairs_graphblas.*     pair list <-> GraphBLAS matrix, for the sparse-matrix tree merge
  exact_sample.cpp      exact answers for a sample of vertices (accuracy score on Friendster)
  eval_sample.cpp       accuracy score: per-vertex min(precision, recall), averaged
  cap_degree.cpp        removes the edges of vertices above a degree cap
prepare.py              converts a SNAP edge list to the input format
prepare_big.cpp         the same conversion, faster, for Friendster
scripts/to_mtx.sh       converts an input graph to MatrixMarket, for CombBLAS
tests/                  correctness tests (run_tests.sh runs all of them)
jobs/                   SLURM scripts for the experiments in the report
scripts/breakdown.py    collects the run logs into one table (time per phase, memory, accuracy)
EXPERIMENTS_REPORT.md   all measured results, in more detail than the report
```

## Requirements

- A C++17 compiler and MPI (the experiments used GCC 14.3.0 and Open MPI 5.0.10).
- Python 3 with NumPy and pandas, for `prepare.py`, the tests and `scripts/breakdown.py`.
- Optional: SuiteSparse:GraphBLAS, for `exact_graphblas` and `whimp_tree_merge`. For example,
  `conda create -p $HOME/opt/graphblas graphblas=10.5`. If it is somewhere else, set `GB_ROOT`.
- Optional: CombBLAS (github.com/PASSIONLab/CombBLAS, built with cmake), for `exact_combblas`.

## Data

The three datasets are from SNAP: com-Amazon, com-LiveJournal and com-Friendster. The job
scripts read them from a `data` folder next to this repository (`../data/amazon.txt`,
`../data/livejournal.txt`, `../data/friendster.txt`).

```
mkdir -p ../data
wget -P ../data https://snap.stanford.edu/data/bigdata/communities/com-amazon.ungraph.txt.gz
wget -P ../data https://snap.stanford.edu/data/bigdata/communities/com-lj.ungraph.txt.gz
wget -P ../data https://snap.stanford.edu/data/bigdata/communities/com-friendster.ungraph.txt.gz
python3 prepare.py ../data/com-amazon.ungraph.txt.gz ../data/amazon.txt
python3 prepare.py ../data/com-lj.ungraph.txt.gz ../data/livejournal.txt
g++ -O3 -fopenmp -o prepare_big prepare_big.cpp
./prepare_big ../data/com-friendster.ungraph.txt.gz ../data/friendster.txt
```

In the converted file the first line is `n m`, followed by one line `u v` per edge, with
0 <= u < v < n.

## Build and test

```
make                 # the three methods, exact, exact_sample, eval_sample, cap_degree
make graphblas       # exact_graphblas (needs GraphBLAS)
tests/run_tests.sh   # all correctness tests, up to 30 minutes on 8 cores
```

The merge comparison and the CombBLAS reference are built by hand (`GB` and `CB` are the
GraphBLAS and CombBLAS install folders):

```
mpic++ -O3 -std=c++17 -Isrc src/whimp_tree_merge.cpp src/pairs_graphblas.cpp src/common.cpp src/mpi_common.cpp \
    -I$GB/include/suitesparse -L$GB/lib -Wl,-rpath,$GB/lib -lgraphblas -o bin/whimp_tree_merge
mpic++ -O3 -std=c++17 src/exact_combblas.cpp -fopenmp -I$CB/include -L$CB/lib64 \
    -lCombBLAS -lUsortlib -lGraphGenlib -o bin/exact_combblas
```

The tests check the following on small graphs:

- the exact programs agree with a brute-force search;
- the budget method with an unlimited budget finds exactly the exact answer, for 1 to 6
  ranks;
- the counting estimate is unbiased;
- the SimHash estimates are accurate;
- both layouts give the same results.

## Running the methods

```
mpirun -n P bin/whimp_wedge  GRAPH TAU S LAYOUT OUTPUT_PREFIX [SEED]
mpirun -n P bin/whimp_budget GRAPH TAU S LAYOUT OUTPUT_PREFIX BUDGET [SEED]
mpirun -n P bin/whimp_paper  GRAPH TAU S LAYOUT OUTPUT_PREFIX BITS [SEED [SIGMA [SKETCH_MB]]]
```

| Argument | Meaning |
|---|---|
| `TAU` | similarity threshold |
| `S` | sampling rate: the expected number of samples of a pair with cosine 1 |
| `LAYOUT` | `broadcast` or `partitioned` |
| `BUDGET` | number of top-count pairs to verify exactly |
| `BITS` | SimHash signature length, a multiple of 64 |
| `SIGMA` | SimHash filtering threshold (default: TAU) |
| `SKETCH_MB` | memory per batch of fetched signatures, partitioned layout only (default 1024) |

Example: WHIMP on LiveJournal with 44 ranks, tau = 0.5, s = 40 and 256-bit signatures:

```
mkdir -p out
mpirun -n 44 bin/whimp_paper ../data/livejournal.txt 0.5 40 partitioned out/lj 256
```

Each rank writes `OUTPUT_PREFIX.rankR.txt`, with lines `u v value`. The value is the
estimated cosine for counting and WHIMP, and the exact cosine for the budget method. Rank 0
prints a summary as `name value` lines: time of each phase, pair counts and peak memory.

Merge comparison (partitioned wedge counting; MERGE is `alltoall`, `tree` or
`tree-graphblas`):

```
mpirun -n P bin/whimp_tree_merge GRAPH TAU S MERGE OUTPUT_PREFIX [SEED]
```

Exact references (CombBLAS needs a square number of ranks):

```
bin/exact GRAPH TAU OUTPUT
bin/exact_graphblas GRAPH TAU THREADS BLOCK_ROWS OUTPUT
scripts/to_mtx.sh GRAPH.txt && mpirun -n 36 bin/exact_combblas GRAPH.mtx TAU OUTPUT_PREFIX [PHASES]
OMP_NUM_THREADS=44 bin/exact_sample GRAPH TAU PER_BUCKET SEED OUTPUT_PREFIX
bin/eval_sample TRUTH_PREFIX TAU RESULT_PREFIX
python3 tests/compare.py EXACT_FILE RESULT_PREFIX --report --tau TAU   # recall and precision
```

## Reproducing the experiments

The experiments ran on the DEAC cluster: Intel Skylake nodes with 44 cores each, one MPI
rank per core. The scripts in `jobs/` are written for that cluster. Before using them
elsewhere:

- change the `--partition` and `--account` lines, and the `module load` lines;
- create the log folder with `mkdir -p logs`;
- run every script from this folder.

Run `reference.slurm` and `sample.slurm` first. The other scripts score each run against
their output.

| Script | What it runs |
|---|---|
| `jobs/reference.slurm` | exact answers (sequential and GraphBLAS) |
| `jobs/combblas.slurm` | exact answers with CombBLAS, for example `--nodes=2 --ntasks=81` |
| `jobs/sample.slurm DATASET` | exact answers for the sampled vertices (Friendster accuracy score) |
| `jobs/whimp.slurm DATASET main` | 3 methods x 2 layouts x tau {0.5, 0.7, 0.9} x s {10, 40} |
| `jobs/whimp.slurm DATASET bits` | WHIMP with 64 to 1024 bits |
| `jobs/paper.slurm DATASET paper` | WHIMP in the paper's configuration (8192 bits, s = 300) |
| `jobs/paper.slurm friendster "big bigpaper"` | the Friendster runs |
| `jobs/scale.slurm` | the `whimp.slurm` and `paper.slurm` runs for all three datasets at one node count (1, 2 or 4 nodes) |

For example:

```
sbatch --nodes=4 --ntasks-per-node=44 --mem=170G --time=12:00:00 jobs/scale.slurm
python3 scripts/breakdown.py        # writes results/breakdown.csv
```

Results are written to `results/`, and the measured numbers are in `EXPERIMENTS_REPORT.md`.
