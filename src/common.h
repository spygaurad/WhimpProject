#pragma once
// Local (no MPI) building blocks shared by all WHIMP programs and the exact references.
// Sections: 1 graph, 2 partition, 3 pairs, 4 fetched rows and halo, 5 SimHash,
// 6 sampling, 7 output. Every MPI call lives in the programs themselves (and the few
// helpers in mpi_common.h), so the communication of each setup can be read in its main().
#include <string>
#include <vector>
#include <utility>
#include <random>
#include <cstdint>

// ===================================================================== 1. graph
// Compressed sparse row (CSR) storage for a block of rows of an undirected graph.
//   Full graph : first = 0,  nrows = n.
//   Local block: rows first, first+1, ..., first+nrows-1 (global vertex ids).
// Row i (local index) is nbrs[offset[i] .. offset[i+1]-1], sorted ascending.
struct Graph {
    int n = 0;                    // number of vertices in the whole graph
    int first = 0;                // global id of the first stored row
    int nrows = 0;                // number of stored rows
    std::vector<int64_t> offset;  // size nrows+1
    std::vector<int> nbrs;        // concatenated neighbour lists
};

// Build the full CSR graph from an undirected edge list (each edge listed once).
Graph build_graph(int n, const std::vector<std::pair<int,int>>& edges);

// Read "n m" followed by m lines "u v" (0-based, no self loops, no duplicates).
Graph read_graph(const std::string& path);

// Row access by global vertex id.
bool has_row(const Graph& g, int u);
int row_length(const Graph& g, int u);
const int* row_begin(const Graph& g, int u);

// Number of common entries of two sorted lists, and the cosine similarity
// common / sqrt(len_a * len_b) of two 0/1 vectors (0 if either is empty).
int count_common(const int* a, int na, const int* b, int nb);
double cosine(const int* a, int na, const int* b, int nb);

// Degree of every vertex (full graph only) and q[u] = 1/sqrt(deg u) (0 if isolated).
std::vector<int> degrees(const Graph& g);
std::vector<double> inv_sqrt_degree(const std::vector<int>& deg);

// ===================================================================== 2. partition
// Wedge-sampling center weight of every stored row w:  L_w^2, where
// L_w = sum of q[u] over neighbours u of w  (MATLAB: Arw .* Brw with A = B).
std::vector<double> center_weights(const Graph& g, const std::vector<double>& q);

// Split vertices 0..n-1 into p contiguous blocks with about equal total weight.
// Rank r owns vertices start[r] .. start[r+1]-1 (start has p+1 entries).
std::vector<int> partition_by_weight(const std::vector<double>& weight, int p);

// Rank that owns vertex u under the block partition.
int owner_of(const std::vector<int>& start, int u);

// ===================================================================== 3. pairs
// An unordered vertex pair {u,v}, u < v, packed into one 64-bit key: (u << 32) | v.
// Sorting keys sorts pairs by u, then v.
uint64_t make_key(int u, int v);
int key_u(uint64_t key);
int key_v(uint64_t key);

// A distinct pair and how many wedge samples produced it.
struct PairCount {
    uint64_t key;
    uint64_t count;
};

// Sort a list of sampled keys (with repeats) and return each distinct key once
// with its number of occurrences. The result is sorted by key.
std::vector<PairCount> count_pairs(std::vector<uint64_t>& keys);

// Sort (key, count) entries by key and add up the counts of equal keys.
std::vector<PairCount> merge_counts(std::vector<PairCount>& entries);

// Sort entries by key and keep one entry per key (the first): the paper's deduplication.
// Used when the second field is not a count but a value that every copy shares.
std::vector<PairCount> unique_pairs(std::vector<PairCount>& entries);

// Merge two lists that are each sorted by key with distinct keys (one step of a tree
// merge): keys in both lists get their counts added. The result is sorted by key.
std::vector<PairCount> merge_sorted(const std::vector<PairCount>& a, const std::vector<PairCount>& b);

// ===================================================================== 4. fetched rows, halo
// Adjacency rows received from other ranks: row of ids[i] (sorted) is
// nbrs[offset[i] .. offset[i+1]-1]. Filled by fetch_rows (mpi_common.h).
struct RowSet {
    std::vector<int> ids;
    std::vector<int64_t> offset;
    std::vector<int> nbrs;
};

// Row of vertex u: from `fetched` if it is there, otherwise from g.
void find_row(const Graph& g, const RowSet& fetched, int u, const int*& row, int& len);

// A graph with rows first .. last-1 whose offsets come from the global degrees and whose
// neighbour lists are allocated but not filled (to be received with MPI).
Graph empty_block(const std::vector<int>& deg, int first, int last);

// Sorted distinct neighbours of the rows of `block` that lie outside [first, last).
std::vector<int> outside_neighbours(const Graph& block, int first, int last);

// Hybrid layout: a graph indexed by global id (first = 0, nrows = n) holding the rows of
// `block` and the fetched halo rows; every other row is empty.
Graph graph_with_halo(const Graph& block, const RowSet& halo);

// ===================================================================== 5. SimHash
// SimHash (random-hyperplane) signatures for 0/1 adjacency rows, with `bits` hyperplanes
// (a multiple of 64). Hyperplane b gives every vertex x a Gaussian value g_b(x) (from a hash
// of x, as in the paper). Bit b of the signature of u is 1 when the sum of g_b(x) over the
// neighbours x of u is >= 0. For two rows at angle theta, P(bit differs) = theta/pi, so
//   cos(theta) ~= cos(pi * hamming(sig_u, sig_v) / bits).
// More bits give a sharper estimate: standard deviation of the angle ~ pi * sqrt(p(1-p)/bits).
// The signature depends only on the row and the seed, so every rank computes the same one.
const uint64_t SIMHASH_SEED = 12345;

// Signatures held by one rank, `words` 64-bit words per vertex (bits = 64 * words).
//   pos empty: all n vertices, vertex u at data[u*words ..]            (MPI_Allgatherv)
//   pos set  : only some vertices, vertex u at data[pos[u]*words ..],
//              pos[u] = -1 if not held; ids lists the held vertices    (fetch_signatures)
struct Signatures {
    int words = 1;
    std::vector<uint64_t> data;
    std::vector<int> pos;
    std::vector<int> ids;
};

// Signature of one row, written to out[0 .. words-1].
void simhash_row(const int* nbrs, int len, int words, uint64_t* out, uint64_t seed = SIMHASH_SEED);

// Hamming distance of two signatures and the cosine estimate cos(pi * hamming / bits).
int simhash_distance(const uint64_t* a, const uint64_t* b, int words);
double simhash_cosine_from_distance(int hamming, int words);
double simhash_cosine(const uint64_t* a, const uint64_t* b, int words);

// The same for vertices u and v whose signatures `sig` holds (throws if one is missing).
const uint64_t* signature_of(const Signatures& sig, int u);
int simhash_distance(const Signatures& sig, int u, int v);
double simhash_cosine(const Signatures& sig, int u, int v);

// ===================================================================== 6. sampling
// Weighted wedge sampling for cosine similarity (Ballard et al. wedge sampling, WHIMP).
//
// B is the column-normalised adjacency matrix: B[w,u] = A[w,u] * q[u], q[u] = 1/sqrt(deg u),
// so (B^T B)[u,v] = cos(u,v). In the notation of the MATLAB code:
//   ctrweight(w) = Arw(w) * Brw(w) = L_w^2         L_w = sum of q[u] over neighbours u of w
//   I = sample_weighted_nghbrs(K), J = (same)      pick u, v independently, probability q/L_w
// Center w gets k_w samples with E[k_w] = s * L_w^2 (s * L_w^2 rounded down or up at random).
// This is the per-row sample count of WHIMP (k_r ~ ||A_r||_1 ||B_r||_1 / tau) and the same
// as grouping the samples by center in the MATLAB code; each row is read once.
// A sample from center w is the ordered pair (u,v) with probability q_u q_v / L_w^2, so over
// all centers E[count of ordered (u,v)] = s * sum_w q_u q_v A[w,u] A[w,v] = s * cos(u,v):
//   unordered pair u != v: E[count] = 2 s cos(u,v),   estimate cos = count * Z / (2 M),
// where M = number of samples drawn (E[M] = s * Z, Z = sum_w L_w^2 = MATLAB sumw).
// Samples with u == v estimate the diagonal (always 1); they are counted and dropped.
// For a 0/1 graph every entry is nonnegative, so the MATLAB sign step (vals) is always 1.

struct WedgeSampler {
    std::vector<double> weight;      // L_w^2 for every stored row
    std::vector<double> nbr_cdf;     // per row, running sum of q[u]; aligned with g.nbrs
};

// Precompute L_w^2 and the per-row cumulative tables for the rows stored in g.
WedgeSampler build_sampler(const Graph& g, const std::vector<double>& q);

// Index k in [0,len) chosen with probability (cdf[k] - cdf[k-1]) / cdf[len-1].
int random_sample(const double* cdf, int64_t len, std::mt19937_64& rng);

// Index k in [lo,hi) chosen with probability (cdf[k] - cdf[k-1]) / (cdf[hi-1] - base),
// where base = cdf[lo-1] (0 when lo == 0).
int random_sample_from(const double* cdf, int64_t lo, int64_t hi, std::mt19937_64& rng);

// A neighbour of stored row `row` (local index), chosen with probability q[u] / L_row.
int sample_weighted_nghbr(const Graph& g, const WedgeSampler& s, int row, std::mt19937_64& rng);

// Number of samples for a center: x = s * weight rounded down or up at random, E = x.
uint64_t center_samples(double x, std::mt19937_64& rng);

// ---- Path sampling (broadcast and hybrid layouts) ----
// cos(u,v) = sum over w of q_u A[u,w] A[w,v] q_v: the paths u -> w -> v of C = A*A.
// From row u, keep only v > u:
//   L_w(>u) = sum of q_v over neighbours v > u of w        (a suffix of row w's table)
//   R_u     = q_u * sum over neighbours w of u of L_w(>u)  (= sum of cos(u,v) over v > u)
// Row u draws about s * R_u paths: w with probability L_w(>u) / sum, then v > u in row w
// with probability q_v / L_w(>u). So E[count of (u,v)] = s * cos(u,v), estimate = count / s.
// Every pair (u,v) is drawn only from row u, on the rank that owns u: no merge is needed.
// The rank needs the rows of u and of every neighbour w of u (whole graph, or block + halo).
// g must store rows by global id (first = 0, nrows = n); rows never touched may be empty.

// R_u for u = first_u .. last_u-1 (global ids).
std::vector<double> path_weights(const Graph& g, const WedgeSampler& sampler, const std::vector<double>& q,
                                 int first_u, int last_u);

struct SampleStats {
    uint64_t samples = 0;     // wedges drawn (M on this rank)
    uint64_t self_pairs = 0;  // u == v, dropped
    uint64_t rejected = 0;    // dropped by the SimHash filter
    uint64_t kept = 0;        // samples counted
};

// Wedge samples of the stored rows first_row .. last_row-1 (local indices): returns how
// often each kept pair was drawn, sorted by key. If sig is not null, a pair is kept only
// when its SimHash estimate is >= sigma (the WHIMP filter, applied where it is sampled).
// Keys are counted in chunks of SAMPLE_CHUNK, so memory grows with distinct pairs only.
const size_t SAMPLE_CHUNK = size_t(1) << 25;
std::vector<PairCount> sample_wedges(const Graph& g, const WedgeSampler& sampler, int first_row, int last_row,
                                     double s, const Signatures* sig, double sigma,
                                     std::mt19937_64& rng, SampleStats& stats);

// Path samples of rows first_u .. last_u-1 (global ids); same filter and result as
// sample_wedges. All samples of row u are (u, v), so they are counted row by row.
std::vector<PairCount> sample_paths(const Graph& g, const WedgeSampler& sampler, const std::vector<double>& q,
                                    int first_u, int last_u, double s, const Signatures* sig, double sigma,
                                    std::mt19937_64& rng, SampleStats& stats);

// ===================================================================== 7. output
struct Result {
    int u, v;
    double value;           // exact cosine or estimate
};

// One line "u v value" per result.
void write_results(const std::vector<Result>& results, const std::string& path);
