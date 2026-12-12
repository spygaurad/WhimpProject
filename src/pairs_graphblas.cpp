#include "pairs_graphblas.h"
#include <algorithm>
#include <stdexcept>
#include <string>
using namespace std;

// Stop with a message if a GraphBLAS call fails.
static void check(GrB_Info info, const string& what) {
    if (info != GrB_SUCCESS && info != GrB_NO_VALUE)
        throw runtime_error("GraphBLAS error in " + what + " (code " + to_string(int(info)) + ")");
}

void graphblas_start(int threads) {
    check(GrB_init(GrB_NONBLOCKING), "GrB_init");
    check(GrB_Global_set_INT32(GrB_GLOBAL, threads, GxB_NTHREADS), "set threads");
}

void graphblas_stop() { GrB_finalize(); }

GrB_Matrix pairs_to_matrix(const vector<PairCount>& pairs, int n) {
    GrB_Matrix M;
    check(GrB_Matrix_new(&M, GrB_UINT64, n, n), "GrB_Matrix_new");
    if (pairs.empty()) return M;               // GraphBLAS may reject null arrays
    vector<GrB_Index> I(pairs.size()), J(pairs.size());
    vector<uint64_t> X(pairs.size());
    for (size_t k = 0; k < pairs.size(); k++) {
        I[k] = key_u(pairs[k].key);
        J[k] = key_v(pairs[k].key);
        X[k] = pairs[k].count;
    }
    check(GrB_Matrix_build_UINT64(M, I.data(), J.data(), X.data(), X.size(), GrB_PLUS_UINT64), "build");
    return M;
}

void add_into(GrB_Matrix M, GrB_Matrix R) {
    check(GrB_Matrix_eWiseAdd_BinaryOp(M, NULL, NULL, GrB_PLUS_UINT64, M, R, NULL), "eWiseAdd");
}

vector<PairCount> matrix_to_pairs(GrB_Matrix M) {
    GrB_Index nvals;
    check(GrB_Matrix_nvals(&nvals, M), "nvals");
    vector<PairCount> pairs;
    if (nvals == 0) return pairs;
    vector<GrB_Index> I(nvals), J(nvals);
    vector<uint64_t> X(nvals);
    check(GrB_Matrix_extractTuples_UINT64(I.data(), J.data(), X.data(), &nvals, M), "extractTuples");
    pairs.resize(nvals);
    for (GrB_Index k = 0; k < nvals; k++) pairs[k] = {make_key(int(I[k]), int(J[k])), X[k]};
    // Row-wise storage normally returns row-major order; sort only if it did not.
    auto by_key = [](const PairCount& a, const PairCount& b) { return a.key < b.key; };
    if (!is_sorted(pairs.begin(), pairs.end(), by_key)) sort(pairs.begin(), pairs.end(), by_key);
    return pairs;
}
