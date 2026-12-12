// Exact all-pairs cosine similarity by wedge enumeration (serial reference).
//
//module load compilers/gcc/14.3.0
//make bin/exact
//./bin/exact ../data/amazon.txt 0.5 results/amazon-exact.txt
//
// For every vertex u, walk all wedges u - w - v with v > u and count how many
// centers w each v shares with u. cos(u,v) = common / sqrt(deg u * deg v).
#include "common.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <cstdlib>
using namespace std;

// Write every pair u < v with cos >= tau as "u v cos"; return the number written.
// Prints progress to stderr every 1% of the work (wedges = sum of d_w^2 over centers w).
size_t exact_all_pairs(const Graph& g, double tau, ofstream& out, double wedges) {
    vector<int> common(g.n, 0);   // common[v] = shared neighbours of current u and v
    vector<int> touched;          // the v with common[v] > 0, to reset quickly
    size_t pairs = 0;
    double done = 0, next = 0.01 * wedges;
    auto start = chrono::steady_clock::now();
    for (int u = 0; u < g.n; u++) {
        if (done >= next) {
            double sec = chrono::duration<double>(chrono::steady_clock::now() - start).count();
            cerr << "progress " << done / wedges << " seconds " << sec << " pairs " << pairs << endl;
            next += 0.01 * wedges;
        }
        // Count the wedges u - w - v for all v > u.
        const int* nu = row_begin(g, u);
        for (int i = 0; i < row_length(g, u); i++) {
            int w = nu[i];
            done += row_length(g, w);
            const int* nw = row_begin(g, w);
            for (int j = 0; j < row_length(g, w); j++) {
                int v = nw[j];
                if (v <= u) continue;
                if (common[v] == 0) touched.push_back(v);
                common[v]++;
            }
        }
        // Normalise, report, and reset.
        for (int v : touched) {
            double c = common[v] / sqrt(double(row_length(g, u)) * row_length(g, v));
            if (c >= tau) { out << u << ' ' << v << ' ' << c << '\n'; pairs++; }
            common[v] = 0;
        }
        touched.clear();
    }
    return pairs;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        cerr << "Usage: ./bin/exact graph tau output" << endl;
        return 1;
    }
    double tau = atof(argv[2]);
    Graph g = read_graph(argv[1]);
    ofstream out(argv[3]);
    if (!out) { cerr << "cannot open " << argv[3] << endl; return 2; }
    out << setprecision(12);

    // Work of the SpGEMM A*A: one step per wedge u-w-v, sum over centers of d_w^2.
    double wedges = 0;
    for (int w = 0; w < g.n; w++) wedges += double(row_length(g, w)) * row_length(g, w);
    cout << "wedges " << wedges << endl;

    auto start = chrono::steady_clock::now();
    size_t pairs = exact_all_pairs(g, tau, out, wedges);
    out.close();
    double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    cout << "pairs " << pairs << "\nseconds " << seconds << endl;
    return 0;
}
