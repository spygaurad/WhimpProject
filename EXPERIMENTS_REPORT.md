# All-pairs cosine similarity with wedge sampling on MPI — experiment report

Status: 11 December 2026. Covers the 4-node runs (job 8653342, 176 ranks), the exact Friendster references and the Friendster run of the paper's configuration (8192 bits, s = 300), which finished after the 7 December version. The report covers two layouts, replicated and split. Every number comes from the run logs in `results/runs/`, `results/paper/`, `results/sample/`, `results/ref/` and `results/combblas/`, collected into `results/breakdown.csv` by `scripts/breakdown.py`.

**Which runs are used.** LiveJournal was run twice at the main setting (τ = 0.5, s = 40, every method, layout and merge, on 1 and 2 nodes):

| | First round (`-r1` logs) | Second round (`-r2` logs) |
|---|---|---|
| SimHash signs | Old: random ±1 per neighbour | Gaussian, as in the paper (current code) |
| Graph reader | Slower | Faster |
| Mean-over-ranks timers | No | Yes |
| Used in this report for | The rest of the τ × s grid and the LiveJournal bits sweep, marked "first round" wherever SimHash is involved | All timing tables and LiveJournal SimHash accuracy at the main setting |

The ±1 signs inflated the estimates (a sum of ±1 values is often exactly 0, and ties set the bit to 1). The first round's SimHash accuracy is therefore **not** used as a result.

The Amazon paper benchmark and every Friendster run use the Gaussian code. Each configuration was run once (twice for the main LiveJournal setting), so there are no error bars.

**4-node runs.** The 4-node logs (`-n4-p176-…-r1`) are also named `-r1`, but they ran the current code: Gaussian signs, the fast reader and mean-over-ranks timers. They are a single round of everything (Amazon and LiveJournal grids, merges, bit sweep, paper benchmark), so they are used for all 4-node numbers and for SimHash accuracy over the whole τ × s grid.

---

## 0. How to read this report

### 0.1 Names used throughout

| Name in this report | What it is |
|---|---|
| **Counting** | Sample wedges, count the draws of each pair, output pairs with count / s ≥ τ |
| **Counting + verification** | Sample and count, keep the top B pairs by count over all ranks, compute their exact cosine, output those ≥ τ |
| **SimHash filter (WHIMP)** | Sample wedges, estimate each pair's cosine from SimHash signatures at the moment it is drawn, keep only pairs whose estimate is ≥ τ |
| **Replicated** layout | Every rank holds the whole graph (sent with `MPI_Bcast`) |
| **Split** layout | Each rank holds 1/p of the rows; sampled pairs must be merged across ranks |
| **All-to-all merge** | Each rank sends each pair straight to the rank that owns it (`MPI_Alltoallv`) |
| **Tree merge** | Ranks merge pairwise in log₂ p rounds towards rank 0, which then hands the pairs back out (`MPI_Send/Recv`, then `MPI_Scatterv`) |
| **Tree merge, sparse add** | The same tree, but each step adds two sparse matrices (GraphBLAS) instead of merging sorted lists |

Appendix A maps these names to the program and log-file names.

### 0.2 Symbols

| Symbol | Meaning |
|---|---|
| cos(u, v) | \|N(u) ∩ N(v)\| / √(d_u · d_v) |
| τ | Similarity threshold: we want all pairs with cos ≥ τ |
| s | Sampling rate: the expected number of draws of a pair with cosine 1 |
| Z | Total wedge weight of the graph. Samples drawn ≈ (s / 2) · Z |
| bits | SimHash signature length per vertex |
| p | Number of MPI ranks (44 per node) |
| N | Number of nodes |

### 0.3 Phases of a run (use the same colour for each phase on every slide)

| Phase | What happens | Suggested colour |
|---|---|---|
| Start-up | Rank 0 reads the edge list, computes degrees and sampling weights, distributes rows | grey `#B8BEC8` |
| Signatures | Each rank computes SimHash signatures of its own rows | blue `#257de0` |
| Get signatures | Receive other ranks' signatures: `MPI_Allgatherv` (replicated) or batched fetch (split) | orange `#f47230` |
| Sampling | Draw wedges; count, or filter with SimHash | green `#00b894` |
| Merge | Send each pair to its owner and add up counts (all-to-all) | yellow `#f2a600` |
| Tree: combine | Tree-merge rounds | pink `#ee7fac` |
| Tree: send back | Rank 0 scatters the merged pairs | dark green `#008a17` |
| Select / verify | Apply the threshold. Verification also picks the global top B, fetches rows and computes exact cosines | purple `#6a4ce2` |
| Output | Each rank writes its pairs | red `#ec4647` |
| Waiting | Time spent waiting for the slowest rank | hatched / white |

### 0.4 How time is measured

- Each phase is timed with `MPI_Wtime` on every rank. Rank 0 prints the **slowest rank's** time (`MPI_Allreduce` with `MPI_MAX`). Second-round and later runs also print the **mean over ranks** (`…_seconds_mean`). The total is the job's wall time.
- The breakdown used in every timing table works as follows (`scripts/breakdown.py`):
  - **Start-up** is the slowest rank's time, because rank 0 reads while the others wait.
  - **Every later phase** is the mean over ranks.
  - The first collective after sampling cannot start until the slowest sampler arrives, so (slowest − mean) of sampling is taken out of that phase.
  - **Waiting** = total − all phases, so each bar adds up to the job time.
- Tables also give the **slowest rank's sampling time**, because that is what decides the wall time.
- Older runs without mean timers (first-round grid, the 1024-bit Friendster runs) use the slowest rank per phase, with the leftover time given to merge/select. Their "signatures" phase includes the fetch.

---

## 1. Background for the problem slides

### 1.1 The problem
We want every vertex pair with cos(u, v) ≥ τ, for τ between 0.2 and 0.9. The numerator of the cosine is the number of **wedges** u–w–v, that is, the number of common neighbours w.

### 1.2 Why the exact computation is expensive
Enumerating all wedges costs Σ_w d_w²: a vertex w with d_w neighbours is the centre of d_w² wedges.

| Graph | Vertices | Edges | Max degree | Wedges Σ d_w² | Exact pairs with cos ≥ 0.5 | Wedges per output pair |
|---|---|---|---|---|---|---|
| Amazon | 0.33 M | 0.93 M | 549 | 2.1 × 10⁷ | 769,789 | ≈ 28 |
| LiveJournal | 4.00 M | 34.7 M | 14,815 | 8.6 × 10⁹ | 10,064,283 | ≈ 850 |
| Friendster | 65.6 M | 1,806 M | 5,214 | **1.44 × 10¹²** | 64,315,947 | ≈ 22,500 |

### 1.3 Wedge sampling (Cohen–Lewis)
1. Pick a centre w with probability proportional to its wedge weight.
2. Pick two of its neighbours u and v, each weighted by 1/√degree.
3. Record the pair (u, v).

Then E[draws of (u, v)] = s · cos(u, v), and a pair with cosine c is missed with probability about e^(−s·c).

| s | Miss probability at c = 0.5 | Samples on LiveJournal (Z = 1.99 × 10⁸) | Samples on Friendster (Z = 8.78 × 10⁹) |
|---|---|---|---|
| 1 | 61 % | 1.0 × 10⁸ | 4.4 × 10⁹ |
| 10 | 0.7 % | 1.0 × 10⁹ | 4.4 × 10¹⁰ |
| 40 | 2 × 10⁻⁹ | 4.0 × 10⁹ | 1.76 × 10¹¹ |
| 300 | ≈ 0 | 3.0 × 10¹⁰ | 1.3 × 10¹² |

### 1.4 Where the communication problem comes from
With the graph split over ranks, a pair (u, v) can be drawn on any rank, at any centre w. To count its draws, all copies must end up on one rank, so every sampled pair is sent. Measured on LiveJournal at s = 40 (Section 4.7):
- 4.0 × 10⁹ samples were drawn;
- 1.7 × 10⁹ pairs were sent to the merge;
- the answer has 1.1 × 10⁷ pairs.

The shuffle grows with the number of samples, not with the answer.

### 1.5 Why counts alone are not enough
- **Counts are noisy.** At s = 40, a pair with cosine 0.5 is drawn 20 ± 4.5 times (Poisson), so count / s = 0.5 ± 0.11. Pairs near τ land on the wrong side.
- **A smaller s makes it worse.** At s = 1 the estimate can only be 0, 1, 2, …, so a single draw passes any τ ≤ 1. Measured on Friendster: counting at s = 1 output 4.3 × 10⁹ pairs and scored 0.04 (Section 4.9).
- **Nothing is decided early.** A count is final only after every rank has sent its copies, so every sample must be stored and moved first.

### 1.6 SimHash
- For each of `bits` random directions, every vertex x gets a Gaussian value g_b(x), taken from a hash of x.
- Bit b of a vertex u is 1 when the sum of g_b(x) over u's neighbours x is ≥ 0 (Charikar's random-hyperplane hash).
- The fraction of differing bits between two signatures estimates angle/π, so cos ≈ cos(π · differing / bits).
- A signature costs bits / 8 bytes per vertex.

| Bits | Standard error of the estimate at cos = 0.5 | Bytes per vertex | All Friendster signatures |
|---|---|---|---|
| 256 | ± 0.08 | 32 | 2.1 GB |
| 1024 | ± 0.04 | 128 | 8.4 GB |
| 8192 | ± 0.014 | 1024 | 67 GB |

### 1.7 How WHIMP removes most of the communication (Sharma, Seshadhri, Goel 2017)
1. Each rank signs its own rows.
2. Each rank fetches the signatures of its centres' neighbours. This traffic is ∝ edges × bits and does not depend on s.
3. Each rank samples and judges every pair **on the spot** from 2 × bits of data. Only pairs with estimate ≥ τ leave the rank, so traffic is ∝ the answer.

What gets cheaper is not the number of samples but the number of samples that leave the rank. As Experiments 7 and 9 show, the signature fetch then becomes the main traffic.

---

## 2. Common experimental setup

### 2.1 Hardware and software

| Item | Value |
|---|---|
| Cluster | DEAC (WFU). Partition `large` for multi-node jobs. Pinned to `--constraint=skylake` (nodes cpu-intel-63 … 78) so all timings are on the same node type |
| Node | Intel Skylake, 44 cores, 190 GB physical memory; 170 GB requested per node |
| Node counts | 1, 2 and 4 nodes. Every experiment was run on 4 nodes in one allocation; the planned 8- and 16-node jobs were cancelled |
| Ranks | One MPI rank per core, bound to its core: 44 / 88 / 176 |
| Compiler / MPI | GCC 14.3.0, Open MPI 5.0.10 |
| Code | C++17. One program per method, all sharing the same helper code (graph, sampling, SimHash, row/signature fetch, timers), so differences come from the method and layout. Each program's `main` lists its MPI steps in order |
| Exact references | SuiteSparse:GraphBLAS 10.5 (multithreaded, 1 node, 44 threads) and CombBLAS (distributed SpGEMM; needs a square rank count: 36 = 6 × 6 on 1 node, 81 = 9 × 9 on 2 nodes, 169 = 13 × 13 on 4 nodes) |
| Correctness | Automated suite (`tests/run_tests.sh`). The three exact codes and brute force agree. With an unlimited budget, verification equals exact for 1–6 ranks and every layout. The count estimate is unbiased. The three merges give identical files. Many signature batches give the same result as one batch. The serial unit tests pass on the current code |

### 2.2 Datasets

| Graph | Vertices | Edges | Max degree | Z (wedge weight) | Heaviest centre's share of Z | Used for |
|---|---|---|---|---|---|---|
| Amazon | 0.33 M | 0.93 M | 549 | — | — | Sanity checks; accuracy against signature bits |
| LiveJournal | 3,997,962 | 34,681,189 | 14,815 | 1.99 × 10⁸ | **3.47 %** | Main experiments |
| LiveJournal, degree ≤ 10,000 | 3,997,962 | 34,653,504 (−0.08 %) | 9,442 | 1.86 × 10⁸ | 1.15 % | Load-balance fix (4 nodes, Section 4.5) |
| Friendster | 65,608,366 | 1,806,067,135 | 5,214 | 8.78 × 10⁹ | 0.009 % | Large-scale runs |

### 2.3 Parameters swept

| Parameter | Values |
|---|---|
| τ | 0.2, 0.4, 0.5, 0.6, 0.7, 0.9 (main grid: 0.5, 0.7, 0.9) |
| s | 1, 10, 20, 40, 300 (main grid: 10, 40) |
| bits | 64, 128, 256, 512, 1024, 4096, 8192 (main grid: 256) |
| Verification budget B | 2.5 × the size of the exact answer at that τ (see the caveat in Section 4.1) |
| Seed | 12345 + repetition number (each rank adds its rank) |

### 2.4 Metrics

| Metric | Definition | Available for |
|---|---|---|
| Time | Wall time, and per-phase times (Section 0.4) | All runs |
| Peak memory | Peak resident memory of the busiest node (sum over its ranks); also rank 0's peak | All runs |
| Recall / precision | Against the full exact answer | Amazon, LiveJournal |
| Paper score | The WHIMP paper's per-vertex measure. 1000 vertices are sampled from each degree bucket [10ⁱ, 10ⁱ⁺¹); for each one, the precision and recall of its list of similar vertices are computed against exact (precision = 1 when the list is empty, recall = 1 when there are no true partners). Score = mean of min(precision, recall). "Frac ≥ 0.8" = fraction of sampled vertices with min ≥ 0.8. "Sample precision / recall" pool all pairs of the sampled vertices | All graphs (the only accuracy measure for Friendster) |
| Traffic counters | Samples drawn; samples rejected by SimHash; pairs sent to the merge (after local de-duplication); distinct candidates; output pairs; signatures fetched | All runs |

---

## 3. Implementation: what each setup does, step by step

Every program follows the same numbered steps in its `main`. Steps 1–3 are identical in all of them.

### 3.1 Replicated layout

**Why a broadcast?** A rank samples paths u → w → v starting from the rows u it owns, keeping only v > u. Then w and v can be any vertex, so the rank needs the whole graph. In return, every copy of a pair (u, v) is generated on the owner of u, so no merge is needed.

| # | Step | MPI call |
|---|---|---|
| 1 | Rank 0 reads the edge list, computes degrees and each row's path weight R_u, and cuts the rows into p blocks of equal weight | — (the other ranks wait in `MPI_Barrier`) |
| 2 | Share n, degrees, Z and the block bounds | `MPI_Bcast` (×4) |
| 3 | Copy all neighbour lists to every rank (the row offsets follow from the degrees, so only the lists are sent) | `MPI_Bcast` (one call) |
| 4 | SimHash only: each rank signs its block, then every rank gets every signature | `MPI_Allgatherv` |
| 5 | Sample paths from own rows; count, or filter with SimHash | none |
| 6 | Verification only: pick the global top B by count (exact check needs no communication, all rows are local) | `MPI_Allreduce` (max count), `MPI_Allreduce` (histogram of counts), `MPI_Exscan` (ties) |
| 7 | Write one file per rank; totals and timers to rank 0 | `MPI_Allreduce` |

- **Cost:** memory. LiveJournal is 0.28 GB of neighbour lists per rank, 12 GB per node. Friendster is 14.4 GB per rank, 635 GB per node, so it does not fit.
- The single `MPI_Bcast` of the lists also has a 32-bit count limit (3.6 × 10⁹ ids would not pass `to_int`).

### 3.2 Split layout (the WHIMP paper's layout)
Rows are cut into p contiguous blocks of equal **wedge weight** L_w² (not equal row count). Each rank samples wedges at the centres it owns, so a pair can appear on any rank and must be merged.

| # | Step | MPI call |
|---|---|---|
| 1 | Rank 0 reads and cuts the rows into p blocks of equal wedge weight | — (`MPI_Barrier`) |
| 2 | Share n, degrees, Z and the block bounds | `MPI_Bcast` (×4) |
| 3 | Send each rank its rows: one message per rank. `MPI_Scatterv` is not used because its int displacements overflow on Friendster | `MPI_Send` / `MPI_Recv` |
| 4 | SimHash only: sign own rows; for each batch of own rows (sized to a memory budget, `sketch_mb`), fetch the signatures of all their neighbours | `MPI_Alltoall` (counts) + `MPI_Alltoallv` (ids) + `MPI_Alltoallv` (signatures) per batch; `MPI_Allreduce` (number of batches) |
| 5 | Sample wedges at own centres. SimHash: judge each pair immediately and drop it if the estimate is < τ | none |
| 6 | De-duplicate locally, then send each pair to the owner of u and add up counts (SimHash: drop duplicates, which all carry the same estimate) | `MPI_Alltoall` (counts) + `MPI_Alltoallv` (pairs) |
| 7 | Counting: threshold. Verification: global top B (as 3.1, step 6), then fetch the rows of the v's it doesn't hold, then compute the exact cosine | `MPI_Allreduce` ×2, `MPI_Exscan`; `MPI_Alltoall` + `MPI_Alltoallv` ×2 |
| 8 | Write; totals and timers | `MPI_Allreduce` |

Steps 4 and 6 are the communication. With SimHash, step 6 carries only the pairs that passed.

### 3.3 Merge designs (split layout, counting)

| Design | Steps | MPI calls |
|---|---|---|
| All-to-all | One exchange: each rank sends each pair directly to its owner, which adds up the counts | `MPI_Alltoall` + `MPI_Alltoallv` |
| Tree to rank 0 | log₂ p rounds. In the round with step k = 1, 2, 4, …, rank r with r mod 2k = k sends its sorted list (length first, then pieces of 2²⁶ pairs = 1 GiB) to r − k and is done; rank r with r mod 2k = 0 receives and merges. Rank 0 ends up with every pair, then sends each owner its share | `MPI_Send` / `MPI_Recv` per round, then `MPI_Scatter` (counts) + `MPI_Scatterv` (pairs) |
| Tree, sparse add | The same tree, but each merge step is a GraphBLAS matrix addition M = M + R | the same |

All three give identical output.

### 3.4 Every MPI call used, and why

| Call | What it does | Where we use it |
|---|---|---|
| `MPI_Barrier` | Wait for all ranks | After rank 0's read (so the read is not counted in later phases); end of the tree rounds |
| `MPI_Bcast` | One rank sends the same data to all | n, degrees, Z, block bounds; the whole graph (replicated) |
| `MPI_Send` / `MPI_Recv` | Point to point | Each rank's rows; tree-merge rounds |
| `MPI_Alltoall` | Every rank sends one number to every rank | Tell receivers how much will arrive, so they can size buffers |
| `MPI_Alltoallv` | Every rank sends a block of a different size to every rank | Merging pairs; fetching rows and signatures |
| `MPI_Allgatherv` | Every rank receives every rank's block | All signatures (replicated) |
| `MPI_Scatter` / `MPI_Scatterv` | One rank sends a different block to each | Tree merge: rank 0 hands out the merged pairs |
| `MPI_Allreduce` | Combine one value (or array) from all ranks | Top-B: max count and count histogram; number of signature batches; totals; slowest-rank and mean timers; memory per node |
| `MPI_Exscan` | Prefix sum over ranks | Top-B: which ranks take the pairs tied at the cutoff count |
| `MPI_Comm_split_type` | Group the ranks of one node | Peak memory per node |

Every collective also synchronises, so a slow rank shows up as waiting in the next collective.

### 3.5 Problems we ran into and how we handled them

| Problem | What happened | What we did |
|---|---|---|
| Load balance of the split layout | One LiveJournal centre carries 3.47 % of all wedge weight. A block cannot be smaller than one centre, so at 44 ranks (ideal share 2.3 %) that rank is 1.7× the average, at 88 ranks 3.4× and at 176 ranks 6.8× | Predicted it from the partition alone (Section 4.5) and measured it (Section 4.4: slowest/mean sampling 2.3×, 4.6× and 9.3×). Capped degrees at 10,000, which removes 0.08 % of edges (the WHIMP paper also prunes high-degree vertices): on 4 nodes this cut the imbalance to 3.0× and the paper configuration's time 2.7× |
| 32-bit MPI counts and displacements | Friendster has 3.6 × 10⁹ neighbour ids; `MPI_Scatterv` displacements would overflow | Rows are sent with one `MPI_Send` per rank (each under 2³¹). Tree-merge lists go in 1 GiB pieces. Every count passes through `to_int`, which stops with a message instead of overflowing |
| Signature memory (split) | A rank needs the signatures of all its centres' neighbours; at 8192 bits all of Friendster's are 67 GB | Fetch them in batches sized to a memory budget (512 MB on Friendster): 20 batches at 1024 bits, 153 at 8192 bits |
| Serial start-up | Rank 0 reads a text edge list: 3.7 s on LiveJournal (new reader; 8 s before) and 200 s on Friendster, whatever the node count. The replicated layout also computes every row's path weight serially on rank 0 (6.3 s on LiveJournal) | Accepted as a fixed cost and reported separately |
| Timers that did not add up | Slowest-rank times per phase do not sum to the job time, and waiting hides inside the next collective | Added mean-over-rank timers; second-round runs separate the waiting |
| SimHash with ±1 signs | Ties at a sum of 0 set the bit to 1, which inflated estimates for low-degree pairs | Switched to Gaussian values (a 65,536-entry quantile table indexed by hash bits), as in the paper |
| Tree merge memory | Rank 0 must hold all 10⁹ candidate pairs before scattering them | Measured as a result (Section 4.6); all-to-all is used everywhere else |

---

## 4. Experiments

Each experiment lists its question, its exact setup, the results, and our reading of them. Unless stated otherwise, timing tables use the second-round runs.

---

### 4.1 Experiment 1 — Cost of each method, with no merge (replicated layout)

**Question.** What does each method cost per phase when there is no communication during sampling?

**Setup.**

| Item | Value |
|---|---|
| Graph | LiveJournal |
| Layout | Replicated |
| Nodes / ranks | 1 / 44, 2 / 88 and 4 / 176 |
| Methods | Counting; counting + verification (B = 25,160,707); SimHash filter (256 bits) |
| τ, s | 0.5, 40 |
| Samples drawn | 3.91 × 10⁹ |
| Runs | `-r2` logs (1 and 2 nodes), 4-node logs |

**Results (seconds; sampling shown as mean over ranks / slowest rank).**

| Method | Nodes | Start-up | Signatures + all-gather | Sampling (mean / slowest) | Select / verify | Output | Waiting | **Total** | Memory per node | Output pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| Counting | 1 | 10.9 | — | 18.8 / 23.8 | 0.1 | 0.1 | 4.7 | **34.6** | 69.6 GB | 10.93 M |
| Counting + verification | 1 | 10.7 | — | 18.8 / 23.8 | 5.5 | 0.1 | 0.9 | **36.0** | 69.8 GB | 9.92 M |
| SimHash filter | 1 | 10.6 | 0.6 + 0.7 | 16.7 / 21.8 | 0.0 | 0.1 | 5.9 | **34.6** | 45.2 GB | 10.47 M |
| Counting | 2 | 10.9 | — | 10.0 / 13.2 | 0.0 | 0.1 | 3.2 | **24.2** | 59.3 GB | 10.93 M |
| Counting + verification | 2 | 10.9 | — | 10.0 / 13.2 | 3.5 | 0.1 | 0.6 | **25.0** | 59.3 GB | 9.92 M |
| SimHash filter | 2 | 10.9 | 0.35 + 0.6 | 8.3 / 11.4 | 0.0 | 0.1 | 4.3 | **24.4** | 45.1 GB | 10.47 M |
| Counting | 4 | 11.3 | — | 5.65 / 7.48 | 0.0 | 0.0 | 1.9 | **18.9** | 50.2 GB | 10.93 M |
| Counting + verification | 4 | 11.4 | — | 5.65 / 7.47 | 2.0 | 0.1 | 0.5 | **19.6** | 50.2 GB | 9.92 M |
| SimHash filter | 4 | 11.1 | 0.23 + 0.58 | 4.18 / 6.24 | 0.0 | 0.0 | 3.3 | **19.4** | 45.0 GB | 10.47 M |

Start-up breaks down as 3.7 s for rank 0 reading the file, 6.3 s for rank 0 computing the path weights (serial), and 0.5–0.8 s for the `MPI_Bcast` of the graph.

**Observations.**
- Sampling is the largest phase on 1 and 2 nodes. Its mean falls by 1.9–2.0× from 1 to 2 nodes and by 3.3–4.0× from 1 to 4 nodes; the slowest rank falls by 3.2–3.5× from 1 to 4 nodes.
- Start-up (about 11 s) does not shrink, so it is 45 % of each 2-node run and **57–60 % of each 4-node run**. Total time fell only 1.8× (34.6 → 18.9 s) for 4× the nodes.
- Even in the replicated layout the slowest sampler is about 1.3× the mean. The waiting (3–6 s) is that gap: path weights balance the work only approximately.
- Verification's select/verify phase (3.5–5.5 s) holds the top-B collectives, which also absorb part of the waiting. The exact checks themselves took 0.4–0.5 s.
- SimHash signatures are cheap at 256 bits (0.35–0.6 s mean, plus 0.6–0.7 s for the all-gather). SimHash sampling is slightly faster than counting because rejected samples are never stored.
- SimHash needed **5–25 GB less per node** than counting, because it does not keep a hash map of every sampled pair. Counting's memory per node falls with more nodes (70 → 59 → 50 GB), since each rank's hash map gets smaller; SimHash stays at 45 GB per node at every node count.

**Caveat.** The verification budget B was set to 2.5 × the size of the exact answer. That uses knowledge of the answer, so this variant is a best case for verification; a real run would have to estimate B.

**Suggested chart.** Stacked vertical bars, one per method × node count, coloured by phase, with waiting hatched.

---

### 4.2 Experiment 2 — Accuracy of the three methods

**Question.** How close is each method to the exact answer, and what limits it?

**Setup.** Replicated layout. Counting and verification: 1 node; their 4-node runs give the same values. SimHash filter: the 4-node runs (current Gaussian code). Accuracy does not depend on the layout or the node count: on 4 nodes the replicated and split layouts give the same SimHash recall to three decimals. Recall and precision are against the exact answers:
- LiveJournal: 10,064,283 pairs at τ = 0.5, ≈ 4.96 M at τ = 0.7 and ≈ 2.28 M at τ = 0.9 (the last two worked out from verification's output and recall);
- Amazon: 769,789 pairs at τ = 0.5.

**Results — LiveJournal (recall / precision).**

| Method | s | τ = 0.5 | τ = 0.7 | τ = 0.9 |
|---|---|---|---|---|
| Counting | 10 | 0.79 / 0.43 | 0.75 / 0.51 | 0.67 / 0.47 |
| Counting | 40 | 0.84 / 0.78 | 0.81 / 0.83 | 0.74 / 0.77 |
| Counting + verification | 10 | 0.80 / 1.00 | 0.85 / 1.00 | 0.79 / 1.00 |
| Counting + verification | 40 | **0.99 / 1.00** | **0.99 / 1.00** | **0.99 / 1.00** |
| SimHash filter, 256 bits | 10 | 0.86 / 0.83 | 0.84 / 0.94 | 0.96 / 0.97 |
| SimHash filter, 256 bits | 40 | 0.86 / 0.83 | 0.84 / 0.94 | 0.96 / 0.97 |

**Results — Amazon (recall / precision, 4 nodes).**

| Method | s | τ = 0.5 | τ = 0.7 | τ = 0.9 |
|---|---|---|---|---|
| Counting | 10 | 0.74 / 0.45 | 0.71 / 0.33 | 0.69 / 0.25 |
| Counting | 40 | 0.79 / 0.75 | 0.76 / 0.65 | 0.77 / 0.63 |
| Counting + verification | 10 | 0.84 / 1.00 | 0.73 / 1.00 | 0.63 / 1.00 |
| Counting + verification | 40 | **0.98 / 1.00** | **0.95 / 1.00** | **0.94 / 1.00** |
| SimHash filter, 256 bits | 10 | 0.81 / 0.81 | 0.78 / 0.85 | 0.99 / 0.94 |
| SimHash filter, 256 bits | 40 | 0.81 / 0.80 | 0.78 / 0.85 | 0.99 / 0.94 |

**Results — the paper's score, τ = 0.4, s = 40, replicated.** Amazon: counting 0.64; verification 0.99; SimHash 256 bits 0.64. LiveJournal (4 nodes): counting 0.60; verification 0.98; SimHash 256 bits 0.53.

**Observations.**
- Verification removes every false pair (precision 1.00). Its recall depends on whether a pair was sampled often enough to enter the top B: 0.80 at s = 10 and 0.99 at s = 40.
- Counting's precision is poor at s = 10 (0.43). Low-cosine pairs drawn a few times pass the threshold, which is the count noise of Section 1.5.
- SimHash at 256 bits balances recall and precision (0.86 / 0.83 at τ = 0.5). Its error (± 0.08 at cos 0.5) puts pairs near τ on both sides. More bits fix that (Experiments 8 and 9).
- SimHash precision rises with τ (0.83 → 0.94 → 0.97 on LiveJournal): the estimate's error shrinks as the cosine approaches 1.
- **For the SimHash filter, s = 10 and s = 40 give the same accuracy.** A pair with cosine ≥ 0.5 is missed at s = 10 with probability 0.7 %, and the filter only needs one draw of a pair to judge it. What is left of the error comes from the 256-bit estimate, not from sampling. Counting and verification, which judge pairs by their count, do need s = 40.

**Suggested chart.** Grouped bars of recall and precision per method at τ = 0.5, s = 40.

---

### 4.3 Experiment 3 — The two layouts on 2 and 4 nodes

**Question.** What does the split layout cost in time, and what does it save in memory, compared with replication?

**Setup.**

| Item | Value |
|---|---|
| Graph | LiveJournal |
| Nodes / ranks | 2 / 88 and 4 / 176 (1-node memory given for comparison) |
| Methods | All three |
| τ, s, bits | 0.5, 40, 256 |
| Merge | All-to-all (split layout only) |
| Runs | `-r2` logs (2 nodes), 4-node logs |

**Results — 2 nodes (seconds; sampling = mean / slowest).**

| Method | Layout | Start-up | Signatures | Get signatures | Sampling | Merge | Select / verify | Output | Waiting | **Total** | Memory per node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Counting | Replicated | 10.9 | — | — | 10.0 / 13.2 | — | 0.0 | 0.1 | 3.2 | **24.2** | 59.3 GB |
| Counting | Split | 4.4 | — | — | 12.8 / **59.4** | 14.9 | 0.1 | 0.1 | **52.9** | **85.1** | 53.4 GB |
| Counting + verification | Replicated | 10.9 | — | — | 10.0 / 13.2 | — | 3.5 | 0.1 | 0.6 | **25.0** | 59.3 GB |
| Counting + verification | Split | 4.3 | — | — | 12.9 / **59.5** | 17.7 | 7.8 | 0.1 | **47.4** | **90.2** | 53.4 GB |
| SimHash filter | Replicated | 10.9 | 0.35 | 0.6 | 8.3 / 11.4 | — | 0.0 | 0.1 | 4.3 | **24.4** | 45.1 GB |
| SimHash filter | Split | 4.3 | 0.34 | 2.4 | 9.0 / **44.2** | **0.65** | 0.0 | 0.1 | **36.9** | **53.8** | **8.1 GB** |

**Results — 4 nodes (seconds; sampling = mean / slowest).**

| Method | Layout | Start-up | Signatures | Get signatures | Sampling | Merge | Select / verify | Output | Waiting | **Total** | Memory per node |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Counting | Replicated | 11.3 | — | — | 5.65 / 7.48 | — | 0.0 | 0.0 | 1.9 | **18.9** | 50.2 GB |
| Counting | Split | 5.2 | — | — | 6.40 / **59.6** | 10.7 | 0.0 | 0.0 | **66.0** | **88.4** | 34.0 GB |
| Counting + verification | Replicated | 11.4 | — | — | 5.65 / 7.47 | — | 2.0 | 0.1 | 0.5 | **19.6** | 50.2 GB |
| Counting + verification | Split | 4.4 | — | — | 6.42 / **59.7** | 10.6 | 23.8 | 0.1 | **55.0** | **100.3** | 33.9 GB |
| SimHash filter | Replicated | 11.1 | 0.23 | 0.58 | 4.18 / 6.24 | — | 0.0 | 0.0 | 3.3 | **19.4** | 45.0 GB |
| SimHash filter | Split | 4.4 | 0.22 | 2.23 | 4.51 / **44.4** | **0.52** | 0.0 | 0.0 | **44.8** | **56.7** | **7.2 GB** |

**Memory per node, 1 → 2 → 4 nodes.**

| Method | Replicated | Split |
|---|---|---|---|
| Counting | 69.6 → 59.3 → 50.2 GB | 91.7 → 53.4 → 34.0 GB |
| SimHash filter | 45.2 → 45.1 → 45.0 GB | 9.5 → 8.1 → 7.2 GB |

**Start-up breakdown on 2 nodes.**

| Layout | File read | Weights | Distribute |
|---|---|---|---|
| Replicated | 3.7 s | 6.3 s (path weights) | 0.8 s (`MPI_Bcast`) |
| Split | 3.7 s | 0.3 s (wedge weights) | 0.3 s (rows) |

**Observations.**
- **Replicated is fastest** while the graph fits: 24 s on 2 nodes, 19 s on 4 nodes.
- **Split with counting** spends 11–15 s merging, but the bigger cost is waiting: 53 s on 2 nodes and **66 s on 4 nodes**. The mean rank finished sampling in 12.8 s (2 nodes) and 6.4 s (4 nodes), while the rank holding the hub needed 59.4–59.6 s on both (Experiments 4 and 5). So the split layout gets *slower* with more nodes (85 → 88 s).
- **Split with the SimHash filter** merges in 0.5–0.65 s instead of 11–15 s and uses **7–8 GB per node instead of 34–53 GB**: the communication and memory WHIMP removes. Its wall time is still set by the hub rank (44 s sampling at both node counts).
- Counting on the split layout uses *more* memory on 1 node than replication (92 vs 70 GB), because the buffers of sampled pairs waiting to be merged are larger than the graph. From 4 nodes on, the split layout uses less (34 vs 50 GB).

**Suggested chart.** Stacked bars for the 3 methods × 2 layouts, one panel per node count (2 and 4), with total time and GB per node above each bar and waiting hatched.

---

### 4.4 Experiment 4 — Scaling from 1 to 2 to 4 nodes, and measured imbalance

**Question.** Does the sampling phase speed up as ranks grow, and how far is the slowest rank from the mean?

**Setup.** LiveJournal, τ = 0.5, s = 40, 256 bits, all methods and layouts, 44 → 88 → 176 ranks (`-r2` logs for 1 and 2 nodes, 4-node logs). Speed-ups in brackets are 1 → 4 nodes.

**Results (seconds).**

| Method | Layout | Sampling mean, 1 → 2 → 4 nodes | Slowest rank, 1 → 2 → 4 nodes | Slowest / mean, 1 → 2 → 4 nodes | Total, 1 → 2 → 4 nodes |
|---|---|---|---|---|---|
| Counting | Replicated | 18.8 → 10.0 → 5.65 (3.3×) | 23.8 → 13.2 → 7.48 (3.2×) | 1.27 → 1.32 → 1.32 | 34.6 → 24.2 → 18.9 |
| Counting | Split | 25.7 → 12.8 → 6.40 (4.0×) | 59.4 → 59.4 → 59.6 (**1.0×**) | **2.31 → 4.64 → 9.32** | 76.3 → 85.1 → **88.4** |
| Counting + verification | Replicated | 18.8 → 10.0 → 5.65 | 23.8 → 13.2 → 7.47 | 1.27 → 1.32 → 1.32 | 36.0 → 25.0 → 19.6 |
| Counting + verification | Split | 25.8 → 12.9 → 6.42 | 59.5 → 59.5 → 59.7 (**1.0×**) | 2.30 → 4.63 → 9.30 | 80.2 → 90.2 → **100.3** |
| SimHash filter | Replicated | 16.7 → 8.3 → 4.18 (4.0×) | 21.8 → 11.4 → 6.24 (3.5×) | 1.30 → 1.38 → 1.49 | 34.6 → 24.4 → 19.4 |
| SimHash filter | Split | 18.2 → 9.0 → 4.51 (4.0×) | 44.2 → 44.2 → 44.4 (**1.0×**) | 2.43 → 4.90 → 9.84 | 52.8 → 53.8 → 56.7 |

**Observations.**
- **The work itself scales in every layout:** mean sampling time halves with each doubling of ranks, 3.3–4.0× from 44 to 176 ranks.
- In the replicated layout the slowest rank also falls (3.2–3.5× from 1 to 4 nodes). The gap to the mean slowly grows (slowest/mean 1.3 → 1.3–1.5), so path weights balance the work less well with more ranks.
- In the split layout the slowest rank **does not move** (59.4 → 59.4 → 59.6 s). It holds the centre with 3.47 % of all wedge weight, and no split can divide one centre. Its time is fixed, so each doubling of the ranks doubles the slowest/mean ratio (2.3 → 4.6 → 9.3), and total time even grows (76 → 85 → 88 s) from more merge traffic over the network.
- The measured ratios (2.3, 4.6, 9.3) are a steady 1.35–1.37× the weight-based prediction (1.71, 3.41, 6.82; Experiment 5). Our likely explanation: a sample at the hub costs more than an average sample (longer rows to search, more distinct pairs to count).
- **Replicated is limited by start-up instead.** Total time drops only 34.6 → 24.2 → 18.9 s because the serial start-up stays at 11 s.
- Amazon is too small for scaling: every run takes under 9 s, dominated by start-up. On 4 nodes the replicated layout takes 0.5–0.7 s and the split layout 2–9 s (Amazon's split imbalance at 176 ranks is 6.75×).

**Suggested chart.** Grouped bars (1, 2, 4 nodes) of sampling time per method × layout, showing both the mean and the slowest rank; or one line per layout of slowest-rank sampling against ranks.

---

### 4.5 Experiment 5 — Load balance of the split layout (partition analysis, no run needed)

**Question.** How unequal is the best possible split of the sampling work as ranks grow?

**Setup.** For each graph and rank count, the rows are cut into p contiguous blocks of equal wedge weight, exactly as in the split layout (`partition_by_weight`). We report the **heaviest block ÷ the average block**, computed by `exact_sample` from the degrees alone (`results/sample/*.log`).

**Results — imbalance (heaviest / average).**

| Graph | Heaviest centre's share of Z | 44 ranks (1 node) | 88 (2) | 176 (4) | 352 (8) | 704 (16) |
|---|---|---|---|---|---|---|
| Amazon | — | 2.45× | 3.89× | 6.75× | — | 26.1× |
| LiveJournal | 3.47 % | 1.71× | 3.41× | 6.82× | 12.2× | 24.4× |
| LiveJournal, degree ≤ 10,000 | 1.15 % | **1.05×** | 1.30× | 2.60× | 4.20× | 8.11× |
| Friendster | 0.009 % | 1.0002× | 1.0004× | 1.001× | 1.02× | 1.05× |

**Measured on 4 nodes (176 ranks): slowest rank's sampling ÷ mean.**

| Graph | Run | Predicted | Measured | Sampling mean / slowest | Total |
|---|---|---|---|---|---|
| LiveJournal | Split, SimHash 256 bits, τ 0.5, s 40 | 6.82× | 9.84× | 4.5 / 44.4 s | 56.7 s |
| LiveJournal | Split, SimHash 8192 bits, τ 0.4, s 300 (paper config) | 6.82× | 8.37× | 98.8 / 827.2 s | **886.7 s** |
| LiveJournal, degree ≤ 10,000 | The same paper config | 2.60× | **2.96×** | 91.5 / 271.1 s | **325.7 s** |
| Friendster | Split, SimHash 8192 bits, τ 0.4, s 40 | 1.001× | 1.09× | 613 / 670 s | 5509 s |

The two paper-config runs scored the same (0.937 and 0.935, Experiment 8), so the cap costs nothing in accuracy here.

**Observations.**
- LiveJournal's imbalance doubles with every doubling of ranks. That is the signature of one indivisible centre, and Experiment 4 measured exactly this behaviour at 1, 2 and 4 nodes.
- **The degree cap works as predicted.** It removes 0.08 % of edges and brought the measured imbalance at 176 ranks from 8.4× down to 3.0×, which made the paper config **2.7× faster** (887 → 326 s) at the same score.
- The cap does not remove the limit, it only moves it: the heaviest capped centre (1.15 % of Z) is still larger than the 0.57 % ideal share at 176 ranks, so 3.0× is left, and the prediction grows to 4.2× at 352 ranks.
- Friendster has no such hub (1.09× measured at 176 ranks), so it is the graph where the split layout can scale.
- The 8- and 16-node runs that would have tested the larger rank counts were cancelled.

**Suggested chart.** Line chart of imbalance against ranks (log–log), one line per graph.

---

### 4.6 Experiment 6 — Merge designs: all-to-all against tree

**Question.** Is a single all-to-all exchange or a tree reduction to rank 0 the better way to merge the sampled pairs?

**Setup.**

| Item | Value |
|---|---|
| Graph | LiveJournal |
| Layout / method | Split, counting |
| τ, s | 0.5, 20 |
| Nodes / ranks | 1 / 44, 2 / 88 and 4 / 176 |
| Samples | 1.99 × 10⁹ |
| Pairs sent to the merge | 1.12 × 10⁹ (1 node), 1.13 × 10⁹ (2 nodes), 1.14 × 10⁹ (4 nodes) |
| Distinct candidates | 1.006 × 10⁹ |
| Output | 12.9 M pairs (recall 0.81, precision 0.63, identical in all three) |
| Runs | `-r2` logs (1 and 2 nodes), 4-node logs |

**Results (seconds).**

| Merge | Nodes | Start-up | Sampling (mean / slowest) | Merge | Tree: combine | Tree: send back | Waiting | **Total** | Rank 0 memory | Busiest node |
|---|---|---|---|---|---|---|---|---|---|---|
| All-to-all | 1 | 4.1 | 13.1 / 29.5 | 3.9 | — | — | 21.2 | **42.6** | **1.2 GB** | 64.0 GB |
| Tree to rank 0 | 1 | 4.1 | 13.2 / 29.5 | — | 30.0 | 8.1 | 19.5 | **75.1** | 30.5 GB | 119.4 GB |
| Tree, sparse add | 1 | 4.1 | 13.2 / 29.7 | — | 89.4 | 10.6 | 20.1 | **137.7** | 48.9 GB | 182.1 GB |
| All-to-all | 2 | 4.3 | 6.4 / 29.5 | 13.2 | — | — | 26.5 | **50.5** | **0.7 GB** | 35.7 GB |
| Tree to rank 0 | 2 | 4.3 | 6.5 / 29.5 | — | 33.7 | 9.5 | 30.3 | **84.4** | 30.5 GB | 89.6 GB |
| Tree, sparse add | 2 | 4.3 | 6.5 / 29.5 | — | 91.1 | 12.1 | 30.6 | **144.7** | 48.9 GB | 137.5 GB |
| All-to-all | 4 | 4.4 | 3.2 / 29.5 | 8.1 | — | — | 33.4 | **49.2** | **0.6 GB** | 23.8 GB |
| Tree to rank 0 | 4 | 4.5 | 3.2 / 29.5 | — | 39.7 | 11.5 | 34.0 | **93.0** | 30.5 GB | 61.6 GB |
| Tree, sparse add | 4 | 4.4 | 3.3 / 29.6 | — | 87.3 | 13.8 | 41.1 | **150.0** | 48.9 GB | 94.1 GB |

The raw slowest-rank timers, which include waiting for the hub sampler, were:

| Merge | 1 node | 2 nodes | 4 nodes |
|---|---|---|---|
| All-to-all exchange | 27.5 s | 40.2 s | 41.8 s |
| Tree: rounds + scatter | 52.4 s + 13.6 s | 58.2 s + 21.3 s | 63.4 s + 25.1 s |
| Sparse add: rounds + scatter | 113.7 s + 15.7 s | 118.0 s + 22.6 s | 113.4 s + 25.1 s |

**Observations.**
- All-to-all was 1.7× faster than the tree on 1 and 2 nodes and 1.9× faster on 4 nodes, and needed under 1.2 GB on rank 0 instead of 30 GB.
- In a tree, a pair can travel log₂ p times, and the last rounds run on only a few ranks while the others wait. The tree's combine and send-back phases grow with the node count (combine 30 → 34 → 40 s, send back 8 → 10 → 12 s), since more of its rounds cross the network.
- Rank 0 must hold all 10⁹ candidate pairs before scattering them, so its memory grows with the candidates, not with the answer, and does not shrink with more nodes (30.5 GB at 1, 2 and 4 nodes).
- Sparse-matrix addition was the slowest (2.9–3.2× all-to-all) and used 49 GB on rank 0. The busiest node reached 182 GB on 1 node, more than the 170 GB requested.
- The same hub imbalance applies here (slowest sampler 29.5 s against a mean of 3–13 s), so all three include 20–41 s of waiting, and the all-to-all total stays at 43–50 s whatever the node count.

**Suggested chart.** Stacked bars (merge design × nodes) with "root GB" above each bar.

---

### 4.7 Experiment 7 — How many sampled pairs cross the network

**Question.** How much does the SimHash filter reduce the pairs sent to the merge, compared with counting, and what does it send instead?

**Setup.** Split layout, all-to-all merge. Counters taken directly from the logs.

| Run | Graph and method | Nodes / ranks | τ | s | bits |
|---|---|---|---|---|---|
| A | LiveJournal, counting | 1 / 44 | 0.5 | 40 | — |
| B | LiveJournal, SimHash filter (Gaussian, `-r2`) | 1 / 44 | 0.5 | 40 | 256 |
| C | Friendster, counting | 4 / 176 | 0.4 | 1 | — |
| D | Friendster, SimHash filter | 4 / 176 | 0.4 | 40 | 1024 |
| E | Friendster, SimHash filter | 4 / 176 | 0.4 | 40 | 8192 |
| F | LiveJournal, SimHash filter (the paper's configuration) | 4 / 176 | 0.4 | 300 | 8192 |

**Results.**

| Run | Samples drawn | Rejected on the spot by SimHash | Pairs sent to the merge | % of samples sent | Output pairs | Signatures fetched |
|---|---|---|---|---|---|---|
| A | 3.99 × 10⁹ | — | 1.68 × 10⁹ | **42.1 %** | 1.09 × 10⁷ | — |
| B | 3.99 × 10⁹ | 3.62 × 10⁹ (90.8 %) | 2.27 × 10⁷ | **0.57 %** | 1.05 × 10⁷ | 2.42 × 10⁷ × 32 B ≈ 0.78 GB |
| C | 4.39 × 10⁹ | — | 4.29 × 10⁹ | **97.7 %** | 4.28 × 10⁹ | — |
| D | 1.76 × 10¹¹ | 1.72 × 10¹¹ (97.9 %) | 1.51 × 10⁸ | **0.086 %** | 9.64 × 10⁷ | 2.59 × 10⁹ × 128 B ≈ **330 GB** |
| E | 1.76 × 10¹¹ | 1.72 × 10¹¹ (97.9 %) | 1.43 × 10⁸ | **0.082 %** | 9.37 × 10⁷ | 3.13 × 10⁹ × 1 KB ≈ **3.2 TB** |
| F | 2.99 × 10¹⁰ | 2.65 × 10¹⁰ (88.7 %) | 5.11 × 10⁷ | **0.17 %** | 1.50 × 10⁷ | 3.39 × 10⁷ × 1 KB ≈ **35 GB** |

**Rough byte estimates for pairs, assuming about 16 bytes per pair message.** A ≈ 27 GB; B ≈ 0.36 GB; D and E ≈ 2.3–2.4 GB; F ≈ 0.82 GB.

**Observations.**
- With counting, 42 % of LiveJournal's samples went to the merge.
- With the SimHash filter, 0.57 % did, a **74× reduction**. On Friendster only 0.08 % of 1.76 × 10¹¹ samples left their rank.
- With the filter, the pairs sent are about 1.5–2× the answer, so pair traffic follows the answer instead of the samples.
- Once pairs are cheap, **fetching signatures becomes the dominant communication**. On LiveJournal at 256 bits it is already 2× the pair bytes, and 42× at the paper's 8192 bits (run F); on Friendster it moved 140× (1024 bits) to 1400× (8192 bits) more bytes than the pairs. This is the cost the paper's design moves to, and it grows with edges × bits.
- Counting at s = 1 on Friendster sent almost every sample, and almost all of them ended up in the output (4.3 × 10⁹ pairs).

**Suggested chart.** Per run, three bars (samples, pairs sent, answer) on a log scale, with "% sent" under each group. A second simple chart: pair bytes against signature bytes for D and E.

---

### 4.8 Experiment 8 — Signature length: accuracy against time

**Question.** How many SimHash bits are needed, and what do they cost?

**Setup A — Amazon, the paper's benchmark (Gaussian code).** Split layout, 1 node / 44 ranks, τ = 0.4, scored with the paper's score at the same threshold, s = 300 (the paper's value; their s = 150 counts ordered pairs) and s = 40.

| Bits | s | Signatures (s) | Sampling (s) | Total (s) | Paper score | Frac ≥ 0.8 |
|---|---|---|---|---|---|---|
| 256 | 300 | 0.19 | 8.7 | 9.2 | 0.64 | 0.37 |
| 1024 | 300 | 0.38 | 9.9 | 10.6 | 0.81 | 0.66 |
| 4096 | 300 | 1.15 | 14.8 | 16.3 | 0.89 | 0.81 |
| 8192 | 300 | 2.18 | 21.2 | 23.6 | **0.92** | 0.85 |
| 256 | 40 | 0.19 | 1.2 | 1.6 | 0.64 | 0.37 |
| 8192 | 40 | 2.17 | 2.9 | **5.3** | **0.92** | 0.85 |

Other Amazon runs at 8192 bits and s = 300:
- τ = 0.2: score 0.93.
- τ = 0.6: score 0.96, with recall 0.94 and precision 0.98 against the full exact answer.
- On 2 nodes the τ = 0.4 run took 20.3 s instead of 23.6 s, and on 4 nodes 21.4 s. The 4-node runs of the whole table gave the same scores (0.64, 0.81, 0.89, 0.92) in 13.2, 21.0, 16.3 and 21.4 s at s = 300 and 10.3 s at 8192 bits, s = 40. Amazon is too small to gain from more nodes on the split layout (imbalance 6.75× at 176 ranks).

**Setup B — LiveJournal bit sweep (Gaussian code).** Replicated, 4 nodes / 176 ranks, τ = 0.7, s = 20, bits ∈ {64, …, 1024}, recall and precision against the full exact answer. (The first-round ±1 sweep on 1 node is replaced by this one.)

| Bits | Signatures (s) | All-gather signatures (s) | Sampling, mean / slowest (s) | Total (s) | Memory per node | Recall / precision |
|---|---|---|---|---|---|---|
| 64 | 0.14 | 0.21 | 2.07 / 3.06 | 15.8 | 40.8 GB | 0.84 / 0.71 |
| 128 | 0.17 | 0.28 | 2.10 / 3.12 | 16.2 | 42.1 GB | 0.84 / 0.87 |
| 256 | 0.23 | 0.57 | 2.21 / 3.32 | 16.6 | 44.8 GB | 0.84 / 0.94 |
| 512 | 0.36 | 1.16 | 2.50 / 3.86 | 18.0 | 50.1 GB | 0.86 / 0.96 |
| 1024 | 0.61 | 2.43 | 2.98 / 4.54 | 19.9 | 60.8 GB | 0.88 / 0.98 |

The same sweep on Amazon (4 nodes) gave recall / precision 0.78 / 0.52, 0.78 / 0.72, 0.78 / 0.85, 0.84 / 0.91, 0.87 / 0.94, every run under 1 s.

**Setup C — LiveJournal, the paper's benchmark (Gaussian code).** Split layout (the paper's), 4 nodes / 176 ranks, τ = 0.4 unless stated, scored with the paper's score on 4 × 1000 sampled vertices. "Fetch + waiting" is explained under the table.

| Bits | s | σ | Signatures (s) | Fetch + waiting (s) | Sampling, mean / slowest (s) | Total (s) | Memory per node | Output pairs | Paper score | Frac ≥ 0.8 | Sample precision / recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 40 | τ | 0.22 | 2.1 | 4.6 / 44.6 | 57.2 | 8.0 GB | 18.3 M | 0.53 | 0.36 | 0.82 / 0.89 |
| 256 | 300 | τ | 0.22 | 2.2 | 34.1 / 335.5 | 349.8 | 19.7 GB | 18.3 M | 0.49 | 0.32 | 0.82 / 0.89 |
| 1024 | 300 | τ | 0.60 | 5.9 | 40.3 / 403.9 | 422.9 | 20.1 GB | 15.4 M | 0.82 | 0.72 | 0.93 / 0.94 |
| 4096 | 300 | τ | 2.24 | 7.0 | 66.3 / 592.0 | 618.8 | 28.0 GB | 15.0 M | 0.91 | 0.86 | 0.96 / 0.97 |
| 8192 | 40 | τ | 4.07 | 108.2 | 13.3 / 110.4 | **147.6** | 42.6 GB | 15.0 M | **0.94** | 0.90 | 0.98 / 0.98 |
| **8192** | **300** | **τ** | 4.06 | 745.1 | 98.8 / 827.2 | **886.7** | 43.2 GB | 15.0 M | **0.94** | 0.90 | 0.98 / 0.98 |
| 8192 | 300 | τ / 2 = 0.2 | 4.08 | 749.9 | 101.6 / 839.0 | 896.4 | 46.6 GB | 58.6 M | 0.25 | 0.12 | 0.43 / 1.00 |
| 8192, degree ≤ 10,000 | 300 | τ | 4.32 | 193.5 | 91.5 / 271.1 | **325.7** | 42.2 GB | 14.9 M | 0.94 | 0.90 | 0.97 / 0.98 |

The paper's configuration at the other thresholds: τ = 0.6 in 889.5 s, score **0.98** (recall 0.99, precision 0.98 against the full exact answer); τ = 0.2 in 895.3 s, score 0.86.

Our setups on the same score (τ = 0.4, s = 40, replicated, 4 nodes): counting 0.60 in 18.9 s; counting + verification 0.98 in 19.3 s (B = 2.5 × the paper configuration's output); SimHash 256 bits 0.53 in 19.6 s (split 57.2 s, same score).

**Why "fetch + waiting" is so large at 8192 bits.** At 8192 bits a rank's neighbour signatures exceed the 1 GB batch budget, so each rank fetches them in 2 batches and samples between the two fetches. The second fetch is a collective, so it cannot finish until the hub rank has sampled its first batch. The fetch timer therefore contains most of the waiting for the hub rank. Evidence: the same fetch takes 108 s at s = 40, 193 s on the capped graph and 745 s at s = 300, while the signatures moved are about the same in all three (3.39–3.42 × 10⁷ × 1 KB). With one batch (≤ 4096 bits) the fetch itself takes 2–7 s and the waiting appears after sampling instead.

**Observations.**
- The paper's score on Amazon rose from 0.64 to 0.92 as bits went from 256 to 8192, the paper's setting. On LiveJournal it rose from 0.49 to 0.94.
- At 8192 bits, **s = 40 gave the same score as s = 300 in a fraction of the time**: a quarter on Amazon (5.3 s against 23.6 s), a sixth on LiveJournal (148 s against 887 s). Bits buy accuracy; beyond s = 40, more samples bought nothing here. At 256 bits more samples even lowered the score slightly (0.53 → 0.49), because more low-cosine pairs get a chance to pass a noisy filter.
- On the replicated sweep, bits mostly buy precision: from 64 to 1024 bits LiveJournal's precision rose 0.71 → 0.98 while recall moved only 0.84 → 0.88.
- **σ = τ / 2** (the choice in the paper's theorem, which lowers the filter's threshold to keep more true pairs) gave recall 1.00 but precision 0.43 and 3.9× the output, so the score fell to 0.25 (Amazon: 0.33). Every run above uses σ = τ.
- On LiveJournal, verification on the replicated layout reached a higher score (0.98) than the paper's configuration (0.94) in 19 s instead of 887 s. That needs the graph on every rank and a budget chosen from the answer size (Section 4.1, caveat).
- Cost grows with bits in three places: computing signatures (linear in bits), every comparison during sampling (bits / 64 machine words per pair; LiveJournal mean sampling 34 → 99 s from 256 to 8192 bits), and memory and traffic for signatures (Experiment 7).

**Suggested chart.** Two simple panels: score against bits, and total time against bits (Amazon and LiveJournal, s = 300), with the s = 40 point at 8192 bits marked.

---

### 4.9 Experiment 9 — Friendster, 1.8 billion edges

**Question.** Can the problem run at all on a few nodes, where does the time go, and how accurate is it?

**Setup.**

| Item | Value |
|---|---|
| Graph | Friendster |
| Layout | Split. Replicated would need 635 GB per node |
| Methods | SimHash filter at 1024 and 8192 bits, s = 40; the paper's configuration (8192 bits, s = 300) on 4 nodes; counting at s = 1 only. Counting + verification was not run (see the end of this section) |
| τ | 0.4 (also 0.6 for SimHash 1024) |
| Nodes / ranks | 2 / 88 and 4 / 176 |
| Signature batching | 512 MB budget per rank: 20 batches at 1024 bits, 153 at 8192 bits |
| Accuracy | The paper's score at the same τ, on 4 × 1000 sampled vertices (38,841 exact pairs among them) |

**Results.**

| Method | τ | Nodes | Start-up | Own signatures | Fetch signatures | Sampling | Merge | Output | **Total** | Memory per node | Output pairs | Paper score | Frac ≥ 0.8 | Sample precision / recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SimHash 1024 | 0.4 | 2 | 276 s | 1224 s (incl. fetch) | ← | 525 s | — | 26 s | **2008 s (33.5 min)** | 129.7 GB | 96.4 M | 0.92 | 0.88 | 0.90 / 0.89 |
| SimHash 1024 | 0.4 | 4 | 240 s | 817 s (incl. fetch) | ← | 263 s | 15 s | 20 s | **1326 s (22.1 min)** | 117.8 GB | 96.4 M | **0.92** | 0.88 | 0.90 / 0.89 |
| SimHash 1024 | 0.6 | 4 | 241 s | 798 s (incl. fetch) | ← | 265 s | — | 10 s | **1287 s (21.5 min)** | 117.3 GB | 37.5 M | **0.98** | 0.97 | 0.89 / 0.88 |
| SimHash 8192 | 0.4 | 2 | 238 s | mean 381 | **mean 3876** | 1381 s (mean 1268) | — | 1 s | **7000 s (116.7 min)** | **185.8 GB** | 93.7 M | **0.97** | 0.95 | **0.98 / 0.93** |
| SimHash 8192 | 0.4 | 4 | 240 s | 869 s (mean 195) | **3817 s (mean 3755)** | 670 s (mean 613) | 6 s | 20 s | **5509 s (91.8 min)** | **170.9 GB** | 93.7 M | **0.97** | 0.95 | **0.98 / 0.93** |
| SimHash 8192, s = 300 (paper's configuration) | 0.4 | 4 | 263 s | 884 s (mean 198) | **14,476 s (mean 13,892)** | 4917 s (mean 4596) | 9 s | 20 s | **19,670 s (5.46 h)** | **172.1 GB** | 93.7 M | **0.97** | 0.95 | **0.98 / 0.93** |
| Counting | 0.4 | 2 | — | — | — | — | — | — | **360 s** | 176.2 GB | 4.28 × 10⁹ | 0.04 | — | 0.001 / 0.43 |
| Counting | 0.4 | 4 | 241 s | — | — | 8.6 s (mean; slowest 10.9) | 38 s | 42 s | **340 s (5.7 min)** | 116.9 GB | 4.28 × 10⁹ | **0.04** | 0.008 | 0.001 / 0.44 |

Notes on the table:
- The start-up phase breaks down as about 200 s for rank 0 reading the text file, 28 s for weights and 13 s for distributing rows.
- The 1024-bit runs predate the separate fetch timer, so their "own signatures" column includes the fetch.
- All rows use s = 40 except the paper's configuration (s = 300). It ran as the last step of job 8653342 on 4 nodes. The 2-node attempt stopped with an MPI error ("Socket closed") and has no result.

**Observations.**
- **SimHash filter, 1024 bits, 4 nodes:** 22 minutes, 118 GB per node, score 0.92 at τ = 0.4 and 0.98 at τ = 0.6.
- **8192 bits** raised the score to 0.97 (sample precision 0.98, recall 0.93) but took 4.2× longer (92 min).
  - **69 % of that time was in the signature fetch:** 3.13 × 10⁹ signatures of 1 KB, about 3.2 TB in 153 batches. The fetch timer also contains waiting (see the s = 300 comparison below).
  - Sampling grew 2.5×, because each comparison is now 128 words.
  - The node peak (170.9 GB) reached the 170 GB requested. 8192 bits on 4 nodes is at the memory limit.
- **2 → 4 nodes at 1024 bits:** total time fell by 1.5×. Sampling fell by 2.0× (good balance, Experiment 5), signatures by 1.5×, and start-up stayed fixed at about 240 s.
- **2 → 4 nodes at 8192 bits:** total time fell by only 1.27× (117 → 92 min). Sampling halved (mean 1268 → 613 s) and own signatures halved (381 → 195 s), but the signature fetch timer did not shrink (mean 3876 → 3755 s). The same 3.13 × 10⁹ signatures are fetched at both node counts, but the timer also contains waiting for ranks still sampling, so these two runs alone do not show how much of it is transfer. The 2-node run peaked at 186 GB per node, over the 170 GB requested.
- **s = 300 against s = 40 (8192 bits, 4 nodes).** 7.5× the samples (1.32 × 10¹² against 1.76 × 10¹¹) gave 5 more output pairs and the same score, precision and recall, in 3.6× the time (5.46 h against 92 min). As on Amazon and LiveJournal (Experiment 8), s = 40 is enough. The remaining error comes from the 8192-bit estimate near τ, not from sampling.
- **What the fetch timer measures.** Both runs fetched the same 3.13 × 10⁹ signatures in the same 153 batches, yet the fetch took 3.7× longer at s = 300 (mean 13,892 s against 3,755 s). The timer includes waiting:
  - each batch's fetch is a collective, so it cannot finish until every rank has sampled its previous batch (the code notes this at the fetch timer in `whimp_paper.cpp`);
  - batches are cut by neighbour count (memory), not by sampling work, so the b-th batch carries different amounts of work on different ranks, although each rank's total is balanced (1.07× at s = 300).
  - Assuming the waiting grows in proportion to s and the rest does not, the two runs give about 2,200 s of fixed cost (building the id lists and moving the signatures) and about 1,560 s of waiting in the s = 40 fetch. This is an estimate from two points, not a measurement; a separate timer for the wait would settle it.
  - It is the same effect as on LiveJournal (Experiment 8, Setup C), but Friendster has no hub, so the wait does not come from one slow rank.
- **With the filter, the cost moves from pairs to signatures.** Signatures were 62 % of the time at 1024 bits and 85 % at 8192 bits (own signatures plus the fetch timer, which includes waiting). On LiveJournal sampling dominated.
- **Counting at s = 1** was fast (6 min) but useless: 4.3 × 10⁹ output pairs, score 0.04, sample precision 0.001. One draw passes the threshold, so the output is noise.
- **Counting at larger s and counting + verification were not run.** They were ruled out by the memory estimate in the table below, not by a failed run.
  - Counting keeps every sampled pair until the merge. At s = 40 that is about 10¹¹ distinct pairs. Values of s between 1 and 40 were not tried.
  - Counting + verification first does the same counting and merge, so it needs the same memory. At s = 1 almost every count is 1, so the top B would be a random choice among about 4.3 × 10⁹ tied pairs.
- **Why only the SimHash filter ran at s = 40.** The table below summarises what each design would need.

| Design | What a node would hold | Ran? |
|---|---|---|
| Replicated, any method | 44 copies of the graph: 635 GB | no |
| Split, counting at s = 40 | About 10¹¹ distinct pairs × 16 B ≈ 1.6 TB over 4 nodes | no (only s = 1) |
| **Split, SimHash filter** | 1/176 of the graph, one signature batch, the kept pairs: **118 GB measured (1024 bits)** | **yes, 22 min** |

Four nodes have 4 × 170 GB = 680 GB available.

**Suggested chart.** Stacked bars of the runs in minutes (own signatures / fetch / sampling / start-up), with GB and score above each bar.

---

### 4.10 Experiment 10 — Exact references (ground truth and time baseline)

**Question.** How long does the exact answer take, for comparison?

**Setup.** τ = 0.5. Each reference was run once. The serial and GraphBLAS outputs on Friendster are the same size (64,315,947 pairs, 1.73 GB of text).

**LiveJournal.**

| Reference | Hardware | Total time | Sparse product (SpGEMM) | Memory | Pairs |
|---|---|---|---|---|---|
| GraphBLAS, multithreaded | 1 node, 44 threads | 31.0 s | 17.3 s | 18.3 GB | 10,064,283 |
| CombBLAS, distributed | 2 nodes, 81 ranks (9 × 9 grid), 16 phases | 268.2 s (read 9.1 s) | 257.5 s | 19.4 GB per rank | 10,064,283 |
| CombBLAS, distributed | 4 nodes, 169 ranks (13 × 13 grid), 16 phases | 283.5 s (read 6.9 s) | 274.5 s | 12.1 GB per rank | 10,064,283 |
| Sampling, replicated (for comparison) | 2 nodes, 88 ranks | 13–14 s after loading (24–25 s total) | — | 45–59 GB per node | ≈ 10 M |
| Sampling, replicated (for comparison) | 4 nodes, 176 ranks | 7.6–8.3 s after loading (19–20 s total) | — | 45–50 GB per node | ≈ 10 M |

**Amazon.** CombBLAS on 4 nodes (169 ranks, 13 × 13 grid): 13.5 s total, 11.6 s SpGEMM, 769,789 pairs (identical to serial exact). Sampling on 4 nodes, replicated: 0.5–0.7 s.

**Friendster.**

| Reference | Hardware | Total time | Sparse product (SpGEMM) | Peak memory | Pairs |
|---|---|---|---|---|---|
| Serial wedge enumeration | 1 core | 26,017 s (7.2 h) | — | 28 GB | 64,315,947 |
| GraphBLAS, multithreaded | 1 node, 44 threads | **11,700 s (3.25 h)** | 10,303 s | 136 GB | 64,315,947 |
| SimHash filter, 1024 bits, s = 40 (for comparison; τ = 0.4) | 4 nodes, 176 ranks | 1,326 s (22 min) | — | 118 GB per node | 96.4 M (score 0.92) |
| SimHash filter, 1024 bits, s = 40 (for comparison; τ = 0.6) | 4 nodes, 176 ranks | 1,287 s (21 min) | — | 117 GB per node | 37.5 M (score 0.98) |

**Observations.**
- At LiveJournal's size, a multithreaded exact product on one node (31 s total) is in the same range as sampling on 2 nodes (24–25 s total) and on 4 nodes (19–20 s).
- Distributed exact SpGEMM was 8–9× slower than single-node exact on LiveJournal, and did not get faster from 2 to 4 nodes (SpGEMM 257 → 275 s); only its memory per rank fell (19.4 → 12.1 GB). Both CombBLAS outputs match the serial exact answer.
- **On Friendster sampling pays off.** Friendster has 1.44 × 10¹² wedges, 170× LiveJournal, and its exact answer is 6.4× LiveJournal's. Exact GraphBLAS took 3.25 h on one node and 136 GB, 380× its LiveJournal time. The SimHash filter at 1024 bits took 21–22 min on 4 nodes (8.8× faster), at a score of 0.92–0.98. The comparison is not exact: the sampled runs used τ = 0.4 and 0.6 and 4 nodes, the exact runs τ = 0.5 and 1 node.

---

## 5. Summary of findings

1. **Replication with `MPI_Bcast` is the fastest layout while the graph fits** (LiveJournal: 24 s on 2 nodes, 19 s on 4). There is no merge, and mean sampling scales 3.3–4.0× from 1 to 4 nodes. But the serial start-up (11 s) does not shrink and is 57–60 % of a 4-node run, so total time fell only 1.8× for 4× the nodes. It costs 44 copies of the graph per node, which rules out Friendster (635 GB per node).
2. **The split layout is limited by its heaviest centre, not by communication.**
   - On LiveJournal the mean sampling time halved with every doubling of nodes, but the hub rank stayed at 59.4–59.6 s on 1, 2 and 4 nodes. On 4 nodes ranks spent 66 of the 88 s waiting, and the split layout got slower with more nodes (76 → 85 → 88 s).
   - The partition analysis predicts this (imbalance 1.7× → 3.4× → 6.8×; measured 2.3× → 4.6× → 9.3×, a steady 1.36× the prediction).
   - **Capping degrees at 10,000** (0.08 % of edges) cut the measured imbalance at 176 ranks from 8.4× to 3.0× and made the paper's configuration 2.7× faster (887 → 326 s) at the same score.
   - Friendster is balanced (1.09× measured at 176 ranks), and its sampling scaled 2.0× from 2 to 4 nodes.
3. **All-to-all merging beat the tree:** 43–50 s and under 1.2 GB on rank 0, against 75–93 s and 30.5 GB (sparse add: 138–150 s, 49 GB). The tree got slower with more nodes; rank 0's memory does not shrink with more nodes.
4. **The SimHash filter cut the pairs sent from 42 % to 0.57 % of samples** (0.08 % on Friendster), and split-layout memory from 53 to 8 GB per node (7 GB on 4 nodes). That is what lets Friendster run at s = 40.
5. **With the filter, the cost moves to signatures:** 62 % of the Friendster time at 1024 bits and 85 % at 8192 bits. At 8192 bits the fetch moved about 3.2 TB, against about 2.3 GB of pairs. Its timer did not shrink from 2 to 4 nodes (mean 3876 → 3755 s), but it includes waiting for ranks still sampling: at s = 300 the same fetch took 13,892 s (Experiment 9).
6. **Accuracy:**
   - Verification is the most accurate (0.99 / 1.00 on LiveJournal; paper score 0.98) when its budget is right and rows are local or cheap to fetch.
   - The filter's accuracy is set mostly by bits: paper score from 256 to 8192 bits went 0.64 → 0.92 on Amazon and 0.49 → 0.94 on LiveJournal; Friendster 0.92 at 1024 bits and 0.97 at 8192. On the replicated sweep, more bits mostly raise precision (LiveJournal 0.71 → 0.98 from 64 to 1024 bits).
   - s = 40 matched s = 300 on Amazon, LiveJournal and Friendster (LiveJournal: 148 s instead of 887 s; Friendster: 92 min instead of 5.5 h). For the filter, s = 10 and s = 40 gave the same recall and precision.
   - Counting is noisy, and useless at the tiny s that large graphs force (score 0.04 on Friendster at s = 1).
7. **Exact baselines:** on LiveJournal a single-node GraphBLAS product (31 s) is as fast as sampling, and distributed CombBLAS is 8–9× slower and did not speed up from 2 to 4 nodes. On Friendster exact GraphBLAS took 3.25 h and 136 GB on one node, while the SimHash filter took 21–22 min on 4 nodes (score 0.92–0.98).

---

## 6. Run status

| Runs | Job | State (11 Dec) |
|---|---|---|
| **Everything at 4 nodes**: Amazon and LiveJournal main grid (τ × s × layout × method), merges and bits sweep; the Amazon and LiveJournal paper benchmark, capped LiveJournal, ablation and our setups; CombBLAS on Amazon and LiveJournal | 8653342 | **Done**; used throughout this report |
| Friendster paper configuration (8192 bits, s = 300) on 4 nodes | 8653342 (last step) | **Done** (Experiment 9): 5.46 h, same score as s = 40. The 2-node attempt stopped with an MPI error |
| Everything at 8 and 16 nodes | 8653343, 8653529 | Cancelled |
| Exact Friendster: serial and GraphBLAS multithreaded | 8653338, 8653339 | **Done** (Experiment 10) |
| LiveJournal paper benchmark, 2 nodes | 8653299 | Cancelled at start; replaced by the 4-node run |
| CombBLAS exact on Friendster (169 ranks) | — | Not run |
| Friendster counting at s > 1, and counting + verification | — | Not run: the sampled pairs do not fit by estimate (Experiment 9) |

Done since the first version of this report:
- the mean-timer reruns (now used in Experiments 1, 3, 4, 6);
- the Friendster 8192-bit runs at s = 40 on 2 and 4 nodes (Experiment 9);
- scoring of the Friendster counting runs;
- the 4-node job (Experiments 1–8, 10) and the exact Friendster references (Experiment 10);
- the Friendster paper configuration (8192 bits, s = 300) on 4 nodes (Experiment 9).

The 4-node job ran the binaries in `bin/`. The review changes in Section 7 do not change their output.

---

## 7. Code review notes (7 Dec)

**What was checked.**
- The four method programs, the shared helpers and the scoring tools were read end to end against the descriptions in this report.
- The current sources were rebuilt (into `bin-dev/`), the serial unit tests pass, and the SimHash filter on Amazon gives byte-identical output to the binaries the jobs use.

**Matches between code and claims.**
- **Sampling rates.** Split sampling draws (s / 2) · L_w² wedges per centre, so an unordered pair has E[count] = s · cos. Path sampling draws s · R_u from each row u. This matches the logged sample counts: (s / 2) · Z = 3.99 × 10⁹.
- **Pairs sent.** "Pairs sent to the merge" counts pairs after local de-duplication.
- **Verification budget.** It is chosen globally (histogram + `MPI_Exscan`), and exactly B pairs are checked.
- **Score.** The paper score is the per-vertex min(precision, recall), with empty lists counting as 1.

**Corrections made to the report.**
- The replicated layout sends the graph with one `MPI_Bcast`, not in pieces.
- Rows go one `MPI_Send` per rank; only tree-merge lists are sent in 1 GiB pieces.
- The top-B selection uses `MPI_Allreduce` ×2 and `MPI_Exscan`.
- First-round SimHash accuracy came from ±1 signs and was replaced with Gaussian-code results.

**Code cleanups.**
- Fixed the step comments in `whimp_wedge.cpp`, `whimp_budget.cpp` and `whimp_paper.cpp`, which listed `MPI_Bcast` twice.
- Simplified the mean timer in `mpi_common.cpp`.
- Updated an old program name in `tests/check_unbiased.py`.

---

## Appendix A — Names in the logs

| Report name | Program | Log file token |
|---|---|---|
| Counting | `whimp_wedge` | `-wedge-` |
| Counting + verification | `whimp_budget` | `-budget-` (`k` = budget B) |
| SimHash filter | `whimp_paper` | `-paper-` (`k` = bits) |
| Merge experiment | `whimp_tree_merge` | `-tree_merge-alltoall-`, `-tree_merge-tree-`, `-tree_merge-tree-graphblas-` |
| Replicated / Split | layout `broadcast` / `partitioned` | the same tokens |

A log name reads `<graph>-n<nodes>-p<ranks>-<program>-<layout>-t<τ>-s<s>-k<bits or B>[-g<score threshold>]-r<rep>.log`. Each `.log` has a `.recall` file (recall / precision against exact) and, for paper-benchmark runs, an `.eval` file (the paper's score) next to it.

## Appendix B — Regenerating the numbers

```
cd whimp_mpi/simple
python3 scripts/breakdown.py          # writes results/breakdown.csv (one row per run, phases as in Section 0.4)
```

The `breakdown.csv` columns used in this report:
- `total`, `peak_gb_node`, `basis` (`mean` or `max`);
- the phase columns `read` (start-up), `sign`, `fetch_sigs`, `find` (sampling), `merge`, `combine`, `send_back`, `select`, `output`, `wait`;
- `sampling_max`, `sampling_mean`, `recall`, `precision`, `score`, `frac_ge_08`, `pairs`, `samples`.
