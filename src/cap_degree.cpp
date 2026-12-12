// The paper's degree cap (WHIMP section 7 removes the out-edges of accounts with out-degree
// well above 10K). For an undirected graph: remove every edge that touches a vertex of degree
// > cap. Such a vertex becomes isolated (no similar pairs); vertex ids and n are unchanged.
// The cap is applied to the input file, so every program (WHIMP setups and exact references)
// solves the same problem and recall can still be measured.
//
// Usage: ./bin/cap_degree graph.txt cap output.txt
#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <iostream>
using namespace std;

int main(int argc, char** argv) {
    if (argc != 4) {
        cerr << "Usage: ./bin/cap_degree graph.txt cap output.txt" << endl;
        return 1;
    }
    Graph g = read_graph(argv[1]);
    int cap = atoi(argv[2]);
    vector<int> deg = degrees(g);

    // Keep edge {u,v} (listed once, u < v) only if both ends have degree <= cap.
    int64_t kept = 0, removed_vertices = 0, edges = int64_t(g.nbrs.size()) / 2;
    for (int u = 0; u < g.n; u++) {
        if (deg[u] > cap) { removed_vertices++; continue; }
        for (int k = 0; k < deg[u]; k++) {
            int v = row_begin(g, u)[k];
            if (v > u && deg[v] <= cap) kept++;
        }
    }
    FILE* out = fopen(argv[3], "w");
    if (!out) { cerr << "cannot open " << argv[3] << endl; return 1; }
    fprintf(out, "%d %lld\n", g.n, (long long)kept);
    for (int u = 0; u < g.n; u++) {
        if (deg[u] > cap) continue;
        for (int k = 0; k < deg[u]; k++) {
            int v = row_begin(g, u)[k];
            if (v > u && deg[v] <= cap) fprintf(out, "%d %d\n", u, v);
        }
    }
    fclose(out);
    cout << "n " << g.n << "\ncap " << cap << "\nvertices_above_cap " << removed_vertices
         << "\nedges " << edges << "\nedges_kept " << kept << "\nedges_removed " << edges - kept << endl;
    return 0;
}
