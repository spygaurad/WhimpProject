// Exact all-pairs cosine similarity with SuiteSparse:GraphBLAS sparse matrix
// multiplication (SpGEMM), the parallel (OpenMP) reference on one node.
//
//conda create -p $HOME/opt/graphblas graphblas=10.5      (once; DEAC has no module)
//make graphblas
//./bin/exact_graphblas ../data/amazon.txt 0.5 8 100000 results/amazon-graphblas.txt
//
// cos(u,v) = q_u * (A*A)(u,v) * q_v with q = 1/sqrt(degree). To bound memory, C is formed
// one block of rows at a time, and everything after the multiply also runs inside
// GraphBLAS (so it uses all threads), in this order:
//   C = A(rows,:) * A          semiring PLUS_PAIR: counts common neighbours, no multiplies
//   C = triu(C)                keep only v > u
//   C = Dq_rows * C * Dq       scale by q on both sides (diagonal matrices) -> cosines
//   C = select(C >= tau')      keep the answer, tau' = tau (1 - 1e-12): see below
// Only the surviving pairs are copied out of GraphBLAS.
// q_u * count * q_v can round just below a cosine that is exactly tau (degrees 2 and 2
// with one common neighbour: 0.4999999999999999 instead of 0.5). A cosine below tau is
// below it by far more than 1e-12 (c^2 / (d_u d_v) differs from tau^2 by at least
// 1 / (100 d_u d_v) for tau with two decimals), so the relative margin changes no answer.
#include "common.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
extern "C" {
#include <GraphBLAS.h>
}
using namespace std;

// Stop with a message if a GraphBLAS call fails.
void check(GrB_Info info, const string& what) {
    if (info != GrB_SUCCESS && info != GrB_NO_VALUE)
        throw runtime_error("GraphBLAS error in " + what + " (code " + to_string(int(info)) + ")");
}

double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }

// Build the n x n 0/1 adjacency matrix from the CSR graph.
GrB_Matrix build_adjacency(const Graph& g) {
    vector<GrB_Index> I, J;
    for (int u = 0; u < g.n; u++)
        for (int i = 0; i < row_length(g, u); i++) {
            I.push_back(u);
            J.push_back(row_begin(g, u)[i]);
        }
    GrB_Matrix A;
    check(GrB_Matrix_new(&A, GrB_INT64, g.n, g.n), "GrB_Matrix_new");
    if (!I.empty()) {   // GraphBLAS may reject null arrays, even with zero entries
        vector<int64_t> X(I.size(), 1);
        check(GrB_Matrix_build_INT64(A, I.data(), J.data(), X.data(), X.size(), GrB_PLUS_INT64), "build A");
    }
    return A;
}

// Diagonal matrix with q[first .. first+len-1] on the diagonal.
GrB_Matrix diagonal(const vector<double>& q, int first, int len) {
    GrB_Vector d;
    check(GrB_Vector_new(&d, GrB_FP64, len), "new vector");
    vector<GrB_Index> idx(len);
    for (int i = 0; i < len; i++) idx[i] = i;
    if (len > 0) check(GrB_Vector_build_FP64(d, idx.data(), q.data() + first, len, GrB_PLUS_FP64), "build d");
    GrB_Matrix D;
    check(GrB_Matrix_diag(&D, d, 0), "diag");      // allocates the len x len matrix D
    GrB_Vector_free(&d);
    return D;
}

// Rows first .. first+nrows-1: write pairs u < v with cos >= tau. Adds the multiply time to spgemm.
size_t process_block(GrB_Matrix A, GrB_Matrix Dq, const vector<double>& q, int n, int first, int nrows,
                     double tau, ofstream& out, double& spgemm) {
    GrB_Matrix R, C, T, S, Dr;
    check(GrB_Matrix_new(&R, GrB_INT64, nrows, n), "new R");
    check(GrB_Matrix_new(&C, GrB_INT64, nrows, n), "new C");
    check(GrB_Matrix_new(&T, GrB_INT64, nrows, n), "new T");
    check(GrB_Matrix_new(&S, GrB_FP64, nrows, n), "new S");
    vector<GrB_Index> rows(nrows);
    for (int i = 0; i < nrows; i++) rows[i] = first + i;
    check(GrB_Matrix_extract(R, NULL, NULL, A, rows.data(), nrows, GrB_ALL, n, NULL), "extract rows");

    double t = now();
    check(GrB_mxm(C, NULL, NULL, GxB_PLUS_PAIR_INT64, R, A, NULL), "mxm");
    check(GrB_Matrix_wait(C, GrB_MATERIALIZE), "wait");
    spgemm += now() - t;

    // Local row i is vertex first+i: keep column j > first+i, i.e. j - i >= first + 1.
    check(GrB_Matrix_select_INT64(T, NULL, NULL, GrB_TRIU, C, int64_t(first) + 1, NULL), "triu");
    Dr = diagonal(q, first, nrows);
    check(GrB_mxm(S, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, Dr, T, NULL), "scale rows");
    check(GrB_mxm(S, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, S, Dq, NULL), "scale columns");
    check(GrB_Matrix_select_FP64(S, NULL, NULL, GrB_VALUEGE_FP64, S, tau * (1 - 1e-12), NULL), "select >= tau");

    GrB_Index nvals;
    check(GrB_Matrix_nvals(&nvals, S), "nvals");
    if (nvals > 0) {
        vector<GrB_Index> I(nvals), J(nvals);
        vector<double> X(nvals);
        check(GrB_Matrix_extractTuples_FP64(I.data(), J.data(), X.data(), &nvals, S), "extractTuples");
        for (GrB_Index k = 0; k < nvals; k++) out << first + I[k] << ' ' << J[k] << ' ' << X[k] << '\n';
    }
    GrB_Matrix_free(&R); GrB_Matrix_free(&C); GrB_Matrix_free(&T); GrB_Matrix_free(&S); GrB_Matrix_free(&Dr);
    return nvals;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        cerr << "Usage: ./bin/exact_graphblas graph tau threads block_rows output" << endl;
        return 1;
    }
    try {
        double tau = atof(argv[2]);
        int threads = atoi(argv[3]), block = atoi(argv[4]);
        if (threads < 1 || block < 1) throw runtime_error("threads and block_rows must be positive");
        Graph g = read_graph(argv[1]);
        vector<double> q = inv_sqrt_degree(degrees(g));
        ofstream out(argv[5]);
        if (!out) throw runtime_error(string("cannot open ") + argv[5]);
        out << setprecision(12);

        check(GrB_init(GrB_NONBLOCKING), "GrB_init");
        check(GrB_Global_set_INT32(GrB_GLOBAL, threads, GxB_NTHREADS), "set threads");

        double start = now(), spgemm = 0;
        GrB_Matrix A = build_adjacency(g);
        GrB_Matrix Dq = diagonal(q, 0, g.n);
        // Work of A*A = sum of d_w^2 over centers w; progress to stderr every 1% of it.
        vector<int> deg = degrees(g);
        double wedges = 0, done = 0, next = 0;
        for (int d : deg) wedges += double(d) * d;
        cout << "wedges " << wedges << endl;
        size_t pairs = 0;
        for (int first = 0; first < g.n; first += block) {
            int nrows = min(block, g.n - first);
            pairs += process_block(A, Dq, q, g.n, first, nrows, tau, out, spgemm);
            for (int u = first; u < first + nrows; u++)
                for (int i = 0; i < deg[u]; i++) done += deg[row_begin(g, u)[i]];
            if (done >= next) {
                cerr << "progress " << done / wedges << " seconds " << now() - start << " pairs " << pairs << endl;
                next = done + 0.01 * wedges;
            }
        }
        out.close();
        double seconds = now() - start;

        GrB_Matrix_free(&A);
        GrB_Matrix_free(&Dq);
        GrB_finalize();
        cout << "pairs " << pairs << "\nseconds " << seconds << "\nspgemm_seconds " << spgemm
             << "\nthreads " << threads << endl;
    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 2;
    }
    return 0;
}
