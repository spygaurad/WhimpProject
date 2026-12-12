// Local (no MPI) building blocks; see common.h for the sections.
#include "common.h"
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <stdexcept>
using namespace std;

// ===================================================================== 1-2. graph, partition
Graph build_graph(int n, const vector<pair<int,int>>& edges) {
    Graph g;
    g.n = n;
    g.first = 0;
    g.nrows = n;
    g.offset.assign(n + 1, 0);

    // Count the degree of every vertex (each edge appears in two rows).
    for (auto [u, v] : edges) {
        if (u < 0 || v < 0 || u >= n || v >= n || u == v)
            throw runtime_error("invalid edge: endpoints must be distinct and in [0,n)");
        g.offset[u + 1]++;
        g.offset[v + 1]++;
    }
    for (int u = 0; u < n; u++) g.offset[u + 1] += g.offset[u];

    // Fill the rows, then sort each row and reject duplicate edges.
    g.nbrs.resize(2 * edges.size());
    vector<int64_t> pos(g.offset.begin(), g.offset.end() - 1);
    for (auto [u, v] : edges) {
        g.nbrs[pos[u]++] = v;
        g.nbrs[pos[v]++] = u;
    }
    for (int u = 0; u < n; u++) {
        auto b = g.nbrs.begin() + g.offset[u];
        auto e = g.nbrs.begin() + g.offset[u + 1];
        sort(b, e);
        if (adjacent_find(b, e) != e) throw runtime_error("duplicate undirected edge in input");
    }
    return g;
}

Graph read_graph(const string& path) {
    // Read the file in large blocks and parse the numbers by hand: istream >> is too slow
    // for Friendster (3.6 billion numbers, about 30 GB of text).
    FILE* in = fopen(path.c_str(), "rb");
    if (!in) throw runtime_error("cannot open " + path);
    vector<char> buf(1 << 24);
    size_t len = 0, pos = 0;
    bool eof = false;
    // Next non-negative integer in the file, or -1 at the end of the file.
    auto next = [&]() -> long long {
        long long x = -1;
        while (true) {
            if (pos == len) {
                if (eof) return x;
                len = fread(buf.data(), 1, buf.size(), in);
                pos = 0;
                if (len == 0) { eof = true; return x; }
            }
            char c = buf[pos];
            if (c >= '0' && c <= '9') { x = (x < 0 ? 0 : x * 10) + (c - '0'); pos++; }
            else if (x >= 0) return x;
            else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') pos++;
            else { fclose(in); throw runtime_error("unexpected character in " + path); }
        }
    };
    long long n = next(), m = next();
    if (n < 0 || m < 0) { fclose(in); throw runtime_error("cannot read header 'n m' from " + path); }
    vector<pair<int,int>> edges(m);
    for (auto& e : edges) {
        long long u = next(), v = next();
        if (u < 0 || v < 0) { fclose(in); throw runtime_error("fewer edges than declared in " + path); }
        e = {int(u), int(v)};
    }
    bool extra = next() >= 0;
    fclose(in);
    if (extra) throw runtime_error("more edges than declared in " + path);
    return build_graph(int(n), edges);
}

bool has_row(const Graph& g, int u) {
    return u >= g.first && u < g.first + g.nrows;
}

int row_length(const Graph& g, int u) {
    int i = u - g.first;
    return int(g.offset[i + 1] - g.offset[i]);
}

const int* row_begin(const Graph& g, int u) {
    return g.nbrs.data() + g.offset[u - g.first];
}

int count_common(const int* a, int na, const int* b, int nb) {
    int i = 0, j = 0, common = 0;
    while (i < na && j < nb) {
        if (a[i] == b[j]) { common++; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    return common;
}

double cosine(const int* a, int na, const int* b, int nb) {
    if (na == 0 || nb == 0) return 0;
    return count_common(a, na, b, nb) / sqrt(double(na) * nb);
}

vector<int> degrees(const Graph& g) {
    vector<int> deg(g.n);
    for (int u = 0; u < g.n; u++) deg[u] = row_length(g, u);
    return deg;
}

vector<double> inv_sqrt_degree(const vector<int>& deg) {
    vector<double> q(deg.size(), 0.0);
    for (size_t u = 0; u < deg.size(); u++)
        if (deg[u] > 0) q[u] = 1.0 / sqrt(double(deg[u]));
    return q;
}

vector<double> center_weights(const Graph& g, const vector<double>& q) {
    vector<double> weight(g.nrows);
    for (int i = 0; i < g.nrows; i++) {
        double L = 0;
        for (int64_t k = g.offset[i]; k < g.offset[i + 1]; k++) L += q[g.nbrs[k]];
        weight[i] = L * L;
    }
    return weight;
}

vector<int> partition_by_weight(const vector<double>& weight, int p) {
    int n = weight.size();
    double total = 0;
    for (double w : weight) total += w;

    // Block r starts at the first vertex whose preceding weight reaches r*total/p.
    vector<int> start(p + 1, n);
    start[0] = 0;
    int r = 1;
    double before = 0;
    for (int w = 0; w < n && r < p; w++) {
        while (r < p && before >= r * total / p) start[r++] = w;
        before += weight[w];
    }
    return start;   // unassigned entries stay n (empty blocks at the end)
}

int owner_of(const vector<int>& start, int u) {
    // Last r with start[r] <= u; empty blocks (start[r] == start[r+1]) are skipped.
    return int(upper_bound(start.begin(), start.end() - 1, u) - start.begin()) - 1;
}

// ===================================================================== 3. pairs
uint64_t make_key(int u, int v) {
    if (u > v) swap(u, v);
    return (uint64_t(uint32_t(u)) << 32) | uint32_t(v);
}

int key_u(uint64_t key) { return int(key >> 32); }
int key_v(uint64_t key) { return int(uint32_t(key)); }

vector<PairCount> count_pairs(vector<uint64_t>& keys) {
    sort(keys.begin(), keys.end());
    vector<PairCount> result;
    for (size_t i = 0; i < keys.size(); i++) {
        if (!result.empty() && result.back().key == keys[i]) result.back().count++;
        else result.push_back({keys[i], 1});
    }
    return result;
}

vector<PairCount> merge_counts(vector<PairCount>& entries) {
    sort(entries.begin(), entries.end(),
         [](const PairCount& a, const PairCount& b) { return a.key < b.key; });
    vector<PairCount> result;
    for (const PairCount& e : entries) {
        if (!result.empty() && result.back().key == e.key) result.back().count += e.count;
        else result.push_back(e);
    }
    return result;
}

vector<PairCount> unique_pairs(vector<PairCount>& entries) {
    stable_sort(entries.begin(), entries.end(),
                [](const PairCount& a, const PairCount& b) { return a.key < b.key; });
    vector<PairCount> result;
    for (const PairCount& e : entries)
        if (result.empty() || result.back().key != e.key) result.push_back(e);
    return result;
}

vector<PairCount> merge_sorted(const vector<PairCount>& a, const vector<PairCount>& b) {
    vector<PairCount> result;
    result.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].key < b[j].key) result.push_back(a[i++]);
        else if (b[j].key < a[i].key) result.push_back(b[j++]);
        else { result.push_back({a[i].key, a[i].count + b[j].count}); i++; j++; }
    }
    result.insert(result.end(), a.begin() + i, a.end());
    result.insert(result.end(), b.begin() + j, b.end());
    return result;
}

// ===================================================================== 4. fetched rows, halo
void find_row(const Graph& g, const RowSet& fetched, int u, const int*& row, int& len) {
    auto it = lower_bound(fetched.ids.begin(), fetched.ids.end(), u);
    if (it != fetched.ids.end() && *it == u) {
        size_t i = it - fetched.ids.begin();
        row = fetched.nbrs.data() + fetched.offset[i];
        len = int(fetched.offset[i + 1] - fetched.offset[i]);
        return;
    }
    if (!has_row(g, u)) throw runtime_error("find_row: row was not fetched");
    row = row_begin(g, u);
    len = row_length(g, u);
}

Graph empty_block(const vector<int>& deg, int first, int last) {
    Graph b;
    b.n = deg.size();
    b.first = first;
    b.nrows = last - first;
    b.offset.assign(b.nrows + 1, 0);
    for (int i = 0; i < b.nrows; i++) b.offset[i + 1] = b.offset[i] + deg[first + i];
    b.nbrs.resize(b.offset[b.nrows]);
    return b;
}

vector<int> outside_neighbours(const Graph& block, int first, int last) {
    vector<int> out;
    for (int v : block.nbrs)
        if (v < first || v >= last) out.push_back(v);
    sort(out.begin(), out.end());
    out.erase(unique(out.begin(), out.end()), out.end());
    return out;
}

Graph graph_with_halo(const Graph& block, const RowSet& halo) {
    Graph h;
    h.n = block.n;
    h.first = 0;
    h.nrows = block.n;
    h.offset.assign(int64_t(h.n) + 1, 0);
    for (int u = block.first; u < block.first + block.nrows; u++) h.offset[u + 1] = row_length(block, u);
    for (size_t i = 0; i < halo.ids.size(); i++) h.offset[halo.ids[i] + 1] = halo.offset[i + 1] - halo.offset[i];
    for (int u = 0; u < h.n; u++) h.offset[u + 1] += h.offset[u];
    h.nbrs.resize(h.offset[h.n]);
    for (int u = block.first; u < block.first + block.nrows; u++)
        copy(row_begin(block, u), row_begin(block, u) + row_length(block, u), h.nbrs.begin() + h.offset[u]);
    for (size_t i = 0; i < halo.ids.size(); i++)
        copy(halo.nbrs.begin() + halo.offset[i], halo.nbrs.begin() + halo.offset[i + 1],
             h.nbrs.begin() + h.offset[halo.ids[i]]);
    return h;
}

// ===================================================================== 5. SimHash
// SplitMix64 finaliser: turns a vertex id into 64 well-mixed random bits.
static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Quantiles of the standard normal distribution: table[k] = Phi^-1((k + 0.5) / 65536).
// 16 random bits pick one entry, i.e. a Gaussian value (discretised to 65536 levels),
// for the cost of a table lookup. Built once by bisection on Phi(x) = erfc(-x/sqrt2)/2.
static const vector<float>& gaussian_table() {
    static vector<float> table;
    if (table.empty()) {
        table.resize(65536);
        for (int k = 0; k < 65536; k++) {
            double p = (k + 0.5) / 65536, lo = -10, hi = 10;
            for (int it = 0; it < 60; it++) {
                double mid = (lo + hi) / 2;
                if (0.5 * erfc(-mid / sqrt(2.0)) < p) lo = mid; else hi = mid;
            }
            table[k] = float((lo + hi) / 2);
        }
    }
    return table;
}

void simhash_row(const int* nbrs, int len, int words, uint64_t* out, uint64_t seed) {
    // Word j holds hyperplanes 64j .. 64j+63. Hyperplane b gives neighbour x the Gaussian
    // value g_b(x); four of them come from one 64-bit hash of (word key, x, b/4).
    // sum[b] = sum over neighbours x of g_b(x); bit b is 1 when sum[b] >= 0.
    // Gaussian (not +-1) values as in the paper: with +-1 an even-degree row often sums to
    // exactly 0, and those ties all give bit 1, which inflates the estimate of low-degree pairs.
    const vector<float>& gauss = gaussian_table();
    for (int j = 0; j < words; j++) {
        uint64_t key = mix64(seed + 0x632be59bd9b4e019ULL * uint64_t(j + 1));
        float sum[64] = {0};
        for (int i = 0; i < len; i++) {
            uint64_t x = uint64_t(uint32_t(nbrs[i])) << 4;
            for (int t = 0; t < 16; t++) {
                uint64_t h = mix64(key ^ (x | uint64_t(t)));
                sum[4 * t]     += gauss[h & 0xffff];
                sum[4 * t + 1] += gauss[(h >> 16) & 0xffff];
                sum[4 * t + 2] += gauss[(h >> 32) & 0xffff];
                sum[4 * t + 3] += gauss[h >> 48];
            }
        }
        uint64_t sig = 0;
        for (int b = 0; b < 64; b++)
            if (sum[b] >= 0) sig |= uint64_t(1) << b;
        out[j] = sig;
    }
}

double simhash_cosine(const uint64_t* a, const uint64_t* b, int words) {
    return simhash_cosine_from_distance(simhash_distance(a, b, words), words);
}

int simhash_distance(const uint64_t* a, const uint64_t* b, int words) {
    int hamming = 0;
    for (int j = 0; j < words; j++) hamming += __builtin_popcountll(a[j] ^ b[j]);
    return hamming;
}

double simhash_cosine_from_distance(int hamming, int words) {
    const double PI = 3.14159265358979323846;
    return cos(PI * hamming / (64.0 * words));
}

const uint64_t* signature_of(const Signatures& sig, int u) {
    int64_t i = sig.pos.empty() ? u : sig.pos[u];
    if (i < 0) throw runtime_error("signature of vertex " + to_string(u) + " is not held by this rank");
    return sig.data.data() + i * sig.words;
}

int simhash_distance(const Signatures& sig, int u, int v) {
    return simhash_distance(signature_of(sig, u), signature_of(sig, v), sig.words);
}

double simhash_cosine(const Signatures& sig, int u, int v) {
    return simhash_cosine_from_distance(simhash_distance(sig, u, v), sig.words);
}

// ===================================================================== 6. sampling
WedgeSampler build_sampler(const Graph& g, const vector<double>& q) {
    WedgeSampler s;
    s.weight.resize(g.nrows);
    s.nbr_cdf.resize(g.nbrs.size());
    for (int i = 0; i < g.nrows; i++) {
        double L = 0;
        for (int64_t k = g.offset[i]; k < g.offset[i + 1]; k++) {
            L += q[g.nbrs[k]];
            s.nbr_cdf[k] = L;           // restarts at every row
        }
        s.weight[i] = L * L;
    }
    return s;
}

int random_sample_from(const double* cdf, int64_t lo, int64_t hi, mt19937_64& rng) {
    uniform_real_distribution<double> uniform(0.0, 1.0);
    double base = lo > 0 ? cdf[lo - 1] : 0.0, total = cdf[hi - 1];
    // r in [base, total); the clamp guards against rounding that would give r == total.
    double r = min(base + uniform(rng) * (total - base), nextafter(total, base));
    // First k >= lo with cdf[k] > r. Entries with zero weight can never be chosen.
    return int(upper_bound(cdf + lo, cdf + hi, r) - cdf);
}

int random_sample(const double* cdf, int64_t len, mt19937_64& rng) {
    return random_sample_from(cdf, 0, len, rng);
}

// Row u of the path sampler: cdf[j] = running sum of L_w(>u) over the first j+1 neighbours w
// of u, and pos[j] = index (in row w) of the first neighbour of w that is > u. Returns the sum.
static double path_row(const Graph& g, const WedgeSampler& s, int u, vector<double>& cdf, vector<int64_t>& pos) {
    int64_t du = g.offset[u + 1] - g.offset[u];
    cdf.resize(du);
    pos.resize(du);
    double sum = 0;
    for (int64_t j = 0; j < du; j++) {
        int w = g.nbrs[g.offset[u] + j];
        const int* row = g.nbrs.data() + g.offset[w];
        int64_t dw = g.offset[w + 1] - g.offset[w];
        int64_t k = upper_bound(row, row + dw, u) - row;
        const double* c = s.nbr_cdf.data() + g.offset[w];
        double suffix = k < dw ? c[dw - 1] - (k > 0 ? c[k - 1] : 0.0) : 0.0;
        sum += max(suffix, 0.0);
        cdf[j] = sum;
        pos[j] = k;
    }
    return sum;
}

vector<double> path_weights(const Graph& g, const WedgeSampler& sampler, const vector<double>& q,
                            int first_u, int last_u) {
    vector<double> R(last_u - first_u), cdf;
    vector<int64_t> pos;
    for (int u = first_u; u < last_u; u++) R[u - first_u] = q[u] * path_row(g, sampler, u, cdf, pos);
    return R;
}

vector<PairCount> sample_paths(const Graph& g, const WedgeSampler& sampler, const vector<double>& q,
                               int first_u, int last_u, double s, const Signatures* sig, double sigma,
                               mt19937_64& rng, SampleStats& stats) {
    vector<PairCount> pairs;
    vector<uint64_t> keys;                                          // samples of the current row
    vector<double> cdf;
    vector<int64_t> pos;
    for (int u = first_u; u < last_u; u++) {                        // every row u of my block
        double S = path_row(g, sampler, u, cdf, pos);
        uint64_t k = center_samples(s * q[u] * S, rng);
        if (S <= 0) continue;                                       // no v > u two steps away
        const int* nu = g.nbrs.data() + g.offset[u];
        for (uint64_t i = 0; i < k; i++) {
            stats.samples++;
            int64_t j = random_sample(cdf.data(), cdf.size(), rng);   // in-edge u - w
            int w = nu[j];
            int64_t begin = g.offset[w], dw = g.offset[w + 1] - begin;
            int64_t t = random_sample_from(sampler.nbr_cdf.data() + begin, pos[j], dw, rng);  // out-edge w - v, v > u
            int v = g.nbrs[begin + t];
            if (sig != nullptr && simhash_cosine(*sig, u, v) < sigma) { stats.rejected++; continue; }
            keys.push_back(make_key(u, v));
            stats.kept++;
        }
        vector<PairCount> row = count_pairs(keys);                  // sorted; rows come in order of u
        pairs.insert(pairs.end(), row.begin(), row.end());
        keys.clear();
    }
    return pairs;
}

int sample_weighted_nghbr(const Graph& g, const WedgeSampler& s, int row, mt19937_64& rng) {
    int64_t begin = g.offset[row];
    int64_t len = g.offset[row + 1] - begin;
    int k = random_sample(s.nbr_cdf.data() + begin, len, rng);
    return g.nbrs[begin + k];
}

uint64_t center_samples(double x, mt19937_64& rng) {
    uniform_real_distribution<double> uniform(0.0, 1.0);
    double whole = floor(x);
    return uint64_t(whole) + (uniform(rng) < x - whole ? 1 : 0);
}

vector<PairCount> sample_wedges(const Graph& g, const WedgeSampler& sampler, int first_row, int last_row,
                                double s, const Signatures* sig, double sigma,
                                mt19937_64& rng, SampleStats& stats) {
    vector<PairCount> pairs;
    vector<uint64_t> keys;

    for (int w = first_row; w < last_row; w++) {                     // every center w (K)
        uint64_t k = center_samples(s * sampler.weight[w], rng);
        for (uint64_t i = 0; i < k; i++) {
            stats.samples++;
            int u = sample_weighted_nghbr(g, sampler, w, rng);         // I
            int v = sample_weighted_nghbr(g, sampler, w, rng);         // J
            if (u == v) { stats.self_pairs++; continue; }
            if (sig != nullptr && simhash_cosine(*sig, u, v) < sigma) { stats.rejected++; continue; }
            keys.push_back(make_key(u, v));
            stats.kept++;
        }
        if (keys.size() >= SAMPLE_CHUNK || w == last_row - 1) {     // count this chunk, add it in
            pairs = merge_sorted(pairs, count_pairs(keys));
            keys.clear();
        }
    }
    return pairs;
}

// ===================================================================== 7. output
void write_results(const vector<Result>& results, const string& path) {
    ofstream out(path);
    if (!out) throw runtime_error("cannot open output file " + path);
    out << setprecision(10);
    for (const Result& x : results) out << x.u << ' ' << x.v << ' ' << x.value << '\n';
    if (!out) throw runtime_error("error writing " + path);
}
