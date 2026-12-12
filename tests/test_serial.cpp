// Serial unit tests for the building blocks (no MPI needed).
//
//make bin/test_serial
//./bin/test_serial
#include "common.h"
#include <iostream>
#include <set>
#include <map>
#include <cmath>
#include <random>
#include <stdexcept>
using namespace std;

int failures = 0;
#define CHECK(cond, msg) \
    if (!(cond)) { cerr << "FAIL: " << msg << "   [" << #cond << "]" << endl; failures++; }

// Random simple graph with n vertices and about m edges (deterministic).
Graph random_graph(int n, int m, int seed) {
    mt19937 rng(seed);
    set<pair<int,int>> edges;
    while ((int)edges.size() < m) {
        int u = rng() % n, v = rng() % n;
        if (u != v) edges.insert({min(u, v), max(u, v)});
    }
    return build_graph(n, vector<pair<int,int>>(edges.begin(), edges.end()));
}

// Star 0-1..0-8, a triangle 9-10-11, a tail 8-9, and an isolated vertex 12.
Graph skewed_graph() {
    vector<pair<int,int>> e;
    for (int i = 1; i <= 8; i++) e.push_back({0, i});
    e.push_back({9, 10}); e.push_back({10, 11}); e.push_back({9, 11}); e.push_back({8, 9});
    return build_graph(13, e);
}

// Copy rows first..first+nrows-1 of a full graph into a local block (what scatter_blocks builds).
Graph make_block(const Graph& full, int first, int nrows) {
    Graph b;
    b.n = full.n; b.first = first; b.nrows = nrows;
    b.offset.assign(nrows + 1, 0);
    for (int i = 0; i < nrows; i++) {
        const int* row = row_begin(full, first + i);
        b.nbrs.insert(b.nbrs.end(), row, row + row_length(full, first + i));
        b.offset[i + 1] = b.nbrs.size();
    }
    return b;
}

void test_build_graph() {
    Graph g = build_graph(4, {{0, 2}, {0, 3}, {1, 2}, {1, 3}});
    CHECK(g.n == 4 && g.nbrs.size() == 8, "toy graph size");
    CHECK(row_length(g, 0) == 2 && row_begin(g, 0)[0] == 2 && row_begin(g, 0)[1] == 3, "row of 0 is {2,3}");
    bool threw = false;
    try { build_graph(3, {{0, 1}, {1, 0}}); } catch (const exception&) { threw = true; }
    CHECK(threw, "duplicate edge rejected");
    threw = false;
    try { build_graph(3, {{1, 1}}); } catch (const exception&) { threw = true; }
    CHECK(threw, "self loop rejected");
}

void test_cosine() {
    Graph g = random_graph(60, 200, 1);
    for (int u = 0; u < g.n; u++)
        for (int v = u + 1; v < g.n; v++) {
            set<int> a(row_begin(g, u), row_begin(g, u) + row_length(g, u));
            set<int> b(row_begin(g, v), row_begin(g, v) + row_length(g, v));
            int common = 0;
            for (int x : a) common += b.count(x);
            double expect = (a.empty() || b.empty()) ? 0 : common / sqrt(double(a.size()) * b.size());
            double got = cosine(row_begin(g, u), row_length(g, u), row_begin(g, v), row_length(g, v));
            CHECK(fabs(got - expect) < 1e-12, "cosine " << u << "," << v);
        }
}

void test_pairs() {
    CHECK(make_key(5, 3) == make_key(3, 5), "key is unordered");
    CHECK(key_u(make_key(7, 2)) == 2 && key_v(make_key(7, 2)) == 7, "key unpacks to u<v");
    vector<uint64_t> keys = {make_key(1, 2), make_key(0, 9), make_key(2, 1), make_key(1, 2)};
    vector<PairCount> c = count_pairs(keys);
    CHECK(c.size() == 2 && c[0].key == make_key(0, 9) && c[0].count == 1 && c[1].count == 3, "count_pairs");
    vector<PairCount> e = {{make_key(1, 2), 2}, {make_key(0, 1), 1}, {make_key(1, 2), 5}};
    vector<PairCount> m = merge_counts(e);
    CHECK(m.size() == 2 && m[0].key == make_key(0, 1) && m[1].count == 7, "merge_counts");

    // merge_sorted (one tree-merge step) must equal merge_counts of the concatenation.
    mt19937_64 rng(7);
    for (int trial = 0; trial < 20; trial++) {
        vector<uint64_t> ka, kb;
        for (int i = 0; i < int(rng() % 300); i++) ka.push_back(make_key(rng() % 30, rng() % 30 + 30));
        for (int i = 0; i < int(rng() % 300); i++) kb.push_back(make_key(rng() % 30, rng() % 30 + 30));
        vector<PairCount> a = count_pairs(ka), b = count_pairs(kb);
        vector<PairCount> both = a;
        both.insert(both.end(), b.begin(), b.end());
        vector<PairCount> want = merge_counts(both), got = merge_sorted(a, b);
        bool same = want.size() == got.size();
        for (size_t i = 0; same && i < got.size(); i++)
            same = want[i].key == got[i].key && want[i].count == got[i].count;
        CHECK(same, "merge_sorted == merge_counts of the concatenation (trial " << trial << ")");
    }
}

void test_partition() {
    mt19937 rng(7);
    vector<double> w(50);
    for (auto& x : w) x = (rng() % 4 == 0) ? 0 : rng() % 100;
    w[10] = 5000;                                        // one heavy vertex
    double total = 0, wmax = 0;
    for (double x : w) { total += x; wmax = max(wmax, x); }
    for (int p = 1; p <= 8; p++) {
        vector<int> start = partition_by_weight(w, p);
        CHECK(start.size() == size_t(p + 1) && start[0] == 0 && start[p] == 50, "partition ends, p=" << p);
        for (int r = 0; r < p; r++) {
            CHECK(start[r] <= start[r + 1], "partition monotone, p=" << p);
            double block = 0;
            for (int u = start[r]; u < start[r + 1]; u++) block += w[u];
            CHECK(block <= total / p + wmax + 1e-9, "block weight bounded, p=" << p);
        }
        for (int u = 0; u < 50; u++) {
            int r = owner_of(start, u);
            CHECK(r >= 0 && r < p && start[r] <= u && u < start[r + 1], "owner_of " << u << ", p=" << p);
        }
    }
    vector<int> start = partition_by_weight(vector<double>(5, 0.0), 3);   // all-zero weights
    CHECK(start[0] == 0 && start[3] == 5, "zero weights still cover all vertices");
}

void test_simhash() {
    int a[] = {1, 5, 9, 20}, b[] = {1, 5, 9, 20};
    for (int words : {1, 4}) {
        vector<uint64_t> sa(words), sb(words), na(words);
        simhash_row(a, 4, words, sa.data());
        simhash_row(b, 4, words, sb.data());
        for (int j = 0; j < words; j++) na[j] = ~sa[j];
        CHECK(sa == sb && fabs(simhash_cosine(sa.data(), sb.data(), words) - 1) < 1e-12,
              "identical rows give estimate 1 (words " << words << ")");
        CHECK(fabs(simhash_cosine(sa.data(), na.data(), words) + 1) < 1e-12, "opposite signatures give -1");
    }
    // Two large rows sharing half their entries: cos = 0.5, angle = pi/3, so a bit differs
    // with probability 1/3. With 4 words (256 bits) average over 20 seeds; also check that
    // the words are not copies of each other.
    vector<int> x, y;
    for (int i = 0; i < 4000; i++) { x.push_back(i); y.push_back(i < 2000 ? i : i + 2000); }
    double mean_fraction = 0, mean_estimate = 0;
    for (uint64_t seed = 1; seed <= 20; seed++) {
        uint64_t sx[4], sy[4];
        simhash_row(x.data(), x.size(), 4, sx, seed);
        simhash_row(y.data(), y.size(), 4, sy, seed);
        CHECK(sx[0] != sx[1] && sx[1] != sx[2], "signature words differ");
        int h = 0;
        for (int j = 0; j < 4; j++) h += __builtin_popcountll(sx[j] ^ sy[j]);
        mean_fraction += h / 256.0 / 20;
        mean_estimate += simhash_cosine(sx, sy, 4) / 20;
    }
    CHECK(fabs(mean_fraction - 1.0 / 3) < 0.02, "bit-difference rate for cos 0.5 is " << mean_fraction << " (expect 1/3)");
    CHECK(fabs(mean_estimate - 0.5) < 0.06, "mean SimHash estimate for cos 0.5 is " << mean_estimate);
}

bool same_pairs(const vector<PairCount>& a, const vector<PairCount>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i].key != b[i].key || a[i].count != b[i].count) return false;
    return true;
}

// Chunked counting in sample_wedges gives the same result as counting all keys at once:
// sampling the rows one at a time and merging emulates a chunk of one row.
void check_chunks(const Graph& g) {
    vector<double> q = inv_sqrt_degree(degrees(g));
    WedgeSampler sm = build_sampler(g, q);
    mt19937_64 r1(11), r2(11);
    SampleStats s1, s2;
    vector<PairCount> all = sample_wedges(g, sm, 0, g.nrows, 30, nullptr, 0, r1, s1), merged;
    for (int w = 0; w < g.nrows; w++) merged = merge_sorted(merged, sample_wedges(g, sm, w, w + 1, 30, nullptr, 0, r2, s2));
    CHECK(!all.empty() && same_pairs(all, merged), "chunked counting of wedge samples");
}

// Sample every block r with oversampling s and compare pair counts with 2 s cos.
// One block = one rank; several blocks = several ranks (both layouts sample this way).
void check_frequencies(const Graph& g, const vector<int>& start, double total_samples, const string& name) {
    vector<double> q = inv_sqrt_degree(degrees(g));
    vector<double> w = center_weights(g, q);
    double Z = 0;
    for (double x : w) Z += x;
    double s = total_samples / Z;

    map<uint64_t, uint64_t> count;
    uint64_t self = 0, drawn = 0;
    mt19937_64 rng(99);
    for (size_t r = 0; r + 1 < start.size(); r++) {
        Graph block = make_block(g, start[r], start[r + 1] - start[r]);
        WedgeSampler sampler = build_sampler(block, q);
        SampleStats stats;
        for (const PairCount& c : sample_wedges(block, sampler, 0, block.nrows, s, nullptr, 0, rng, stats))
            count[c.key] += c.count;
        self += stats.self_pairs;
        drawn += stats.samples;
    }
    CHECK(fabs(drawn - s * Z) <= 5 * sqrt(s * Z) + g.n, name << ": samples " << drawn << " expected " << s * Z);
    for (int u = 0; u < g.n; u++)
        for (int v = u + 1; v < g.n; v++) {
            double c = cosine(row_begin(g, u), row_length(g, u), row_begin(g, v), row_length(g, v));
            double expect = 2 * s * c;
            double got = count.count(make_key(u, v)) ? count[make_key(u, v)] : 0;
            CHECK(fabs(got - expect) <= 5 * sqrt(expect) + 1, name << ": pair " << u << "," << v
                  << " count " << got << " expected " << expect);
        }
    // E[self pairs] = s * sum_w sum_u q_u^2 A[w,u] = s * (number of non-isolated vertices).
    int nonisolated = 0;
    for (int u = 0; u < g.n; u++) nonisolated += row_length(g, u) > 0;
    double expect_self = s * nonisolated;
    CHECK(fabs(self - expect_self) <= 5 * sqrt(expect_self) + 1, name << ": self pairs " << self << " expected " << expect_self);
}

// Broadcast layout (whole graph, rows first..last) and local layout (only the block)
// must draw exactly the same samples for the same seed.
void check_layouts_agree(const Graph& g, int first, int last) {
    vector<double> q = inv_sqrt_degree(degrees(g));
    WedgeSampler full = build_sampler(g, q);
    Graph block = make_block(g, first, last - first);
    WedgeSampler part = build_sampler(block, q);
    mt19937_64 r1(5), r2(5);
    SampleStats s1, s2;
    vector<PairCount> a = sample_wedges(g, full, first, last, 50, nullptr, 0, r1, s1);
    vector<PairCount> b = sample_wedges(block, part, 0, block.nrows, 50, nullptr, 0, r2, s2);
    CHECK(same_pairs(a, b) && s1.samples == s2.samples, "whole graph and block draw the same wedge samples");
}

// Path sampling (broadcast / hybrid layouts): every block samples its rows u, and
// E[count of (u,v)] = s * cos(u,v); the sum of R_u is the expected number of samples.
void check_path_frequencies(const Graph& g, const vector<int>& start, double total_samples, const string& name) {
    vector<double> q = inv_sqrt_degree(degrees(g));
    WedgeSampler sampler = build_sampler(g, q);
    vector<double> R = path_weights(g, sampler, q, 0, g.n);
    double Z = 0, sum_cos = 0;
    for (double x : R) Z += x;
    for (int u = 0; u < g.n; u++)
        for (int v = u + 1; v < g.n; v++)
            sum_cos += cosine(row_begin(g, u), row_length(g, u), row_begin(g, v), row_length(g, v));
    CHECK(fabs(Z - sum_cos) < 1e-9 * (1 + sum_cos), name << ": sum of R_u " << Z << " != sum of cos " << sum_cos);
    double s = total_samples / Z;

    map<uint64_t, uint64_t> count;
    uint64_t drawn = 0;
    mt19937_64 rng(7);
    for (size_t r = 0; r + 1 < start.size(); r++) {
        SampleStats stats;
        for (const PairCount& c : sample_paths(g, sampler, q, start[r], start[r + 1], s, nullptr, 0, rng, stats))
            count[c.key] += c.count;
        drawn += stats.samples;
        CHECK(stats.self_pairs == 0, name << ": path sampling drew u == v");
    }
    CHECK(fabs(drawn - s * Z) <= 5 * sqrt(s * Z) + g.n, name << ": samples " << drawn << " expected " << s * Z);
    for (int u = 0; u < g.n; u++)
        for (int v = u + 1; v < g.n; v++) {
            double expect = s * cosine(row_begin(g, u), row_length(g, u), row_begin(g, v), row_length(g, v));
            double got = count.count(make_key(u, v)) ? count[make_key(u, v)] : 0;
            CHECK(fabs(got - expect) <= 5 * sqrt(expect) + 1, name << ": path pair " << u << "," << v
                  << " count " << got << " expected " << expect);
        }
}

// Hybrid layout: a graph with only the rows of the block and of its neighbours (others
// empty) must draw exactly the same path samples as the whole graph (broadcast layout).
void check_halo_agrees(const Graph& g, int first, int last) {
    vector<pair<int, int>> edges;
    set<int> keep;
    for (int u = first; u < last; u++) {
        keep.insert(u);
        for (int i = 0; i < row_length(g, u); i++) keep.insert(row_begin(g, u)[i]);
    }
    Graph h;
    h.n = g.n; h.first = 0; h.nrows = g.n;
    h.offset.assign(g.n + 1, 0);
    for (int u = 0; u < g.n; u++) {
        if (keep.count(u)) h.nbrs.insert(h.nbrs.end(), row_begin(g, u), row_begin(g, u) + row_length(g, u));
        h.offset[u + 1] = h.nbrs.size();
    }
    vector<double> q = inv_sqrt_degree(degrees(g));
    WedgeSampler sg = build_sampler(g, q), sh = build_sampler(h, q);
    mt19937_64 r1(3), r2(3);
    SampleStats s1, s2;
    vector<PairCount> a = sample_paths(g, sg, q, first, last, 40, nullptr, 0, r1, s1);
    vector<PairCount> b = sample_paths(h, sh, q, first, last, 40, nullptr, 0, r2, s2);
    CHECK(!a.empty() && same_pairs(a, b), "broadcast and hybrid (halo) layouts draw the same path samples");
}

void test_sampling() {
    Graph g = skewed_graph();
    check_frequencies(g, {0, g.n}, 2000000, "skewed, one block");
    vector<double> w = center_weights(g, inv_sqrt_degree(degrees(g)));
    check_frequencies(g, partition_by_weight(w, 3), 2000000, "skewed, 3 blocks");
    Graph r = random_graph(40, 120, 3);
    vector<double> wr = center_weights(r, inv_sqrt_degree(degrees(r)));
    check_frequencies(r, partition_by_weight(wr, 4), 2000000, "random, 4 blocks");
    check_layouts_agree(r, 10, 27);
    check_path_frequencies(g, {0, g.n}, 2000000, "skewed, path, one block");
    check_path_frequencies(r, partition_by_weight(wr, 4), 2000000, "random, path, 4 blocks");
    check_halo_agrees(r, 10, 27);
    check_chunks(r);
}

int main() {
    test_build_graph();
    test_cosine();
    test_pairs();
    test_partition();
    test_simhash();
    test_sampling();
    if (failures) { cerr << failures << " check(s) failed" << endl; return 1; }
    cout << "all serial unit tests passed" << endl;
    return 0;
}
