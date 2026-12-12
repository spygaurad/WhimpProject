// Score a result on the sampled vertices of exact_sample, with the WHIMP paper's metric
// (section 7-8): for every sampled vertex x,
//   T = exact partners of x (cos >= tau),  O = partners of x in the result,  H = |T and O|
//   precision = H / |O| (1 if O is empty),  recall = H / |T| (1 if T is empty),
//   score = min(precision, recall)
// reported per degree bucket [10^i, 10^(i+1)) and over all sampled vertices (the paper plots
// the cumulative histogram of the score). Pooled precision / recall over all sampled pairs
// are printed too. Every line of the result counts as an output pair.
//
// Usage: ./bin/eval_sample truth_prefix tau result_prefix [per_vertex.csv]
//   truth_prefix : PREFIX.sample.txt and PREFIX.truth.txt of exact_sample (any tau <= this tau)
//   result_prefix: a file, or PREFIX.rank0.txt, PREFIX.rank1.txt, ...
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

// Call f(u, v, value) for every line "u v value ..." of a file.
template <class F> void read_lines(const string& path, F f) {
    FILE* in = fopen(path.c_str(), "r");
    if (!in) { cerr << "cannot open " << path << endl; exit(1); }
    char line[512];
    while (fgets(line, sizeof line, in)) {
        char* end;
        long u = strtol(line, &end, 10);
        if (end == line) continue;
        char* p = end;
        long v = strtol(p, &end, 10);
        if (end == p) continue;
        f(int(u), int(v), strtod(end, nullptr));
    }
    fclose(in);
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        cerr << "Usage: ./bin/eval_sample truth_prefix tau result_prefix [per_vertex.csv]" << endl;
        return 1;
    }
    string truth = argv[1], result = argv[3];
    double tau = atof(argv[2]);

    // Sampled vertices, their degrees, and their exact partners.
    vector<int> ids, degree;
    unordered_map<int, int> index;
    read_lines(truth + ".sample.txt", [&](int u, int d, double) {
        index[u] = ids.size(); ids.push_back(u); degree.push_back(d);
    });
    size_t k = ids.size();
    vector<vector<int>> T(k), O(k);
    read_lines(truth + ".truth.txt", [&](int u, int v, double c) {
        if (c >= tau) T[index.at(u)].push_back(v);
    });

    // Result files: keep every pair that touches a sampled vertex.
    vector<string> files;
    if (filesystem::is_regular_file(result)) files.push_back(result);
    for (int r = 0; filesystem::exists(result + ".rank" + to_string(r) + ".txt"); r++)
        files.push_back(result + ".rank" + to_string(r) + ".txt");
    if (files.empty()) { cerr << "no result files for " << result << endl; return 1; }
    for (const string& f : files)
        read_lines(f, [&](int u, int v, double) {
            auto a = index.find(u);
            if (a != index.end()) O[a->second].push_back(v);
            auto b = index.find(v);
            if (b != index.end()) O[b->second].push_back(u);
        });

    // Per-vertex scores.
    vector<double> P(k), R(k), S(k);
    vector<size_t> H(k);
    size_t sumT = 0, sumO = 0, sumH = 0;
    for (size_t i = 0; i < k; i++) {
        sort(T[i].begin(), T[i].end());
        sort(O[i].begin(), O[i].end());
        O[i].erase(unique(O[i].begin(), O[i].end()), O[i].end());
        vector<int> both;
        set_intersection(T[i].begin(), T[i].end(), O[i].begin(), O[i].end(), back_inserter(both));
        H[i] = both.size();
        P[i] = O[i].empty() ? 1.0 : double(H[i]) / O[i].size();
        R[i] = T[i].empty() ? 1.0 : double(H[i]) / T[i].size();
        S[i] = min(P[i], R[i]);
        sumT += T[i].size(); sumO += O[i].size(); sumH += H[i];
    }

    // Summary per degree bucket and over all sampled vertices: "name value" lines.
    auto summary = [&](const string& name, const vector<size_t>& members) {
        if (members.empty()) return;
        vector<double> s;
        double mp = 0, mr = 0;
        size_t ge7 = 0, ge8 = 0, ge9 = 0, with_partner = 0;
        for (size_t i : members) {
            s.push_back(S[i]); mp += P[i]; mr += R[i];
            ge7 += S[i] >= 0.7; ge8 += S[i] >= 0.8; ge9 += S[i] >= 0.9; with_partner += !T[i].empty();
        }
        sort(s.begin(), s.end());
        double m = members.size();
        cout << setprecision(4) << name << "_vertices " << members.size() << '\n'
             << name << "_with_partner " << with_partner << '\n'
             << name << "_mean_precision " << mp / m << '\n' << name << "_mean_recall " << mr / m << '\n'
             << name << "_median_min " << s[s.size() / 2] << '\n' << name << "_mean_min "
             << [&] { double t = 0; for (double x : s) t += x; return t / m; }() << '\n'
             << name << "_frac_min_ge_0.7 " << ge7 / m << '\n' << name << "_frac_min_ge_0.8 " << ge8 / m << '\n'
             << name << "_frac_min_ge_0.9 " << ge9 / m << '\n';
    };
    vector<size_t> all;
    vector<vector<size_t>> by_bucket;
    for (size_t i = 0; i < k; i++) {
        size_t b = size_t(floor(log10(double(degree[i])) + 1e-12));
        if (by_bucket.size() <= b) by_bucket.resize(b + 1);
        by_bucket[b].push_back(i);
        all.push_back(i);
    }
    cout << "tau " << tau << "\nsample_pairs_true " << sumT << "\nsample_pairs_output " << sumO
         << "\nsample_pairs_matched " << sumH << setprecision(4)
         << "\nsample_precision " << (sumO ? double(sumH) / sumO : 1.0)
         << "\nsample_recall " << (sumT ? double(sumH) / sumT : 1.0) << '\n';
    summary("all", all);
    for (size_t b = 0; b < by_bucket.size(); b++) summary("deg1e" + to_string(b), by_bucket[b]);

    if (argc == 5) {
        FILE* csv = fopen(argv[4], "w");
        fprintf(csv, "u,degree,true,output,matched,precision,recall,min\n");
        for (size_t i = 0; i < k; i++)
            fprintf(csv, "%d,%d,%zu,%zu,%zu,%.6f,%.6f,%.6f\n", ids[i], degree[i], T[i].size(), O[i].size(), H[i],
                    P[i], R[i], S[i]);
        fclose(csv);
    }
    return 0;
}
