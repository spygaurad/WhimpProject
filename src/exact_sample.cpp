// Ground truth the way the WHIMP paper measured accuracy (section 7): pick a stratified
// sample of vertices, `per_bucket` per degree bucket [10^i, 10^(i+1)), and compute the exact
// similar partners of every sampled vertex only. This is cheap even when the full exact
// answer is not (Friendster): a vertex u costs sum of deg(w) over its neighbours w.
//
// Also prints facts about the graph that decide whether a run fits (max degree, Z, and the
// load balance of the partitioned layout's center weights L_w^2 for several rank counts).
//
// Usage: OMP_NUM_THREADS=44 ./bin/exact_sample graph tau per_bucket seed output_prefix
// Writes PREFIX.sample.txt  "u degree"         (every sampled vertex, also those with no partner)
//        PREFIX.truth.txt   "u v cos"          (u sampled, v any vertex, cos(u,v) >= tau)
// bin/eval_sample then scores a WHIMP output on these vertices.
#include "common.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
using namespace std;

int main(int argc, char** argv) {
    if (argc != 6) {
        cerr << "Usage: ./bin/exact_sample graph tau per_bucket seed output_prefix" << endl;
        return 1;
    }
    double t0 = omp_get_wtime();
    Graph g = read_graph(argv[1]);
    double tau = atof(argv[2]);
    int per_bucket = atoi(argv[3]);
    uint64_t seed = strtoull(argv[4], nullptr, 10);
    string prefix = argv[5];
    double read_seconds = omp_get_wtime() - t0;

    // Facts about the graph.
    vector<int> deg = degrees(g);
    vector<double> q = inv_sqrt_degree(deg);
    vector<double> weight = center_weights(g, q);
    double Z = 0, wmax = 0;
    for (double w : weight) { Z += w; wmax = max(wmax, w); }
    cout << setprecision(6) << "n " << g.n << "\nedges " << g.nbrs.size() / 2
         << "\nmax_degree " << *max_element(deg.begin(), deg.end()) << "\nZ_wedge " << Z
         << "\nmax_center_weight_share " << wmax / Z << endl;
    for (int p : {44, 88, 176, 352, 704}) {
        vector<int> start = partition_by_weight(weight, p);
        double heaviest = 0;
        for (int r = 0; r < p; r++) {
            double b = 0;
            for (int u = start[r]; u < start[r + 1]; u++) b += weight[u];
            heaviest = max(heaviest, b);
        }
        cout << "partitioned_imbalance_p" << p << ' ' << heaviest / (Z / p) << endl;
    }

    // Stratified sample: shuffle each degree bucket, keep the first per_bucket vertices.
    vector<vector<int>> buckets;
    for (int u = 0; u < g.n; u++) {
        if (deg[u] == 0) continue;
        size_t b = size_t(floor(log10(double(deg[u])) + 1e-12));
        if (buckets.size() <= b) buckets.resize(b + 1);
        buckets[b].push_back(u);
    }
    mt19937_64 rng(seed);
    vector<int> sample;
    for (auto& bucket : buckets) {
        shuffle(bucket.begin(), bucket.end(), rng);
        bucket.resize(min<size_t>(bucket.size(), per_bucket));
        sample.insert(sample.end(), bucket.begin(), bucket.end());
    }
    sort(sample.begin(), sample.end());

    // Exact partners of every sampled vertex: count the common neighbours of u with every v
    // two steps away (one counter array per thread), keep cos >= tau.
    vector<vector<pair<int,double>>> partners(sample.size());
    #pragma omp parallel
    {
        vector<int> common(g.n, 0), touched;
        #pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < sample.size(); i++) {
            int u = sample[i];
            for (int a = 0; a < deg[u]; a++) {
                int w = row_begin(g, u)[a];
                for (int b = 0; b < deg[w]; b++) {
                    int v = row_begin(g, w)[b];
                    if (v == u) continue;
                    if (common[v]++ == 0) touched.push_back(v);
                }
            }
            sort(touched.begin(), touched.end());
            for (int v : touched) {
                double c = common[v] / sqrt(double(deg[u]) * deg[v]);
                if (c >= tau) partners[i].push_back({v, c});
                common[v] = 0;
            }
            touched.clear();
        }
    }

    ofstream fs(prefix + ".sample.txt"), ft(prefix + ".truth.txt");
    ft << setprecision(10);
    size_t total = 0;
    for (size_t i = 0; i < sample.size(); i++) {
        fs << sample[i] << ' ' << deg[sample[i]] << '\n';
        for (auto [v, c] : partners[i]) ft << sample[i] << ' ' << v << ' ' << c << '\n';
        total += partners[i].size();
    }
    for (size_t b = 0; b < buckets.size(); b++)
        cout << "bucket_" << b << "_vertices " << buckets[b].size() << endl;
    cout << "sampled " << sample.size() << "\ntruth_pairs " << total << "\nread_seconds " << read_seconds
         << "\nseconds " << omp_get_wtime() - t0 << endl;
    return 0;
}
