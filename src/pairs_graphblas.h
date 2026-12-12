#pragma once
#include "common.h"
#include <vector>
extern "C" {
#include <GraphBLAS.h>
}

// Pair counts as a sparse n x n GraphBLAS matrix: entry (u, v) = count of pair {u,v}, u < v.
// This is what the tree-graphblas merge uses for each merge step.

void graphblas_start(int threads);          // GrB_init + number of threads per rank
void graphblas_stop();                      // GrB_finalize

// Build the matrix from a list of distinct pairs (GrB_Matrix_build, duplicates summed).
GrB_Matrix pairs_to_matrix(const std::vector<PairCount>& pairs, int n);

// One merge step: M = M + R on the union of their entries (GrB_eWiseAdd with PLUS).
void add_into(GrB_Matrix M, GrB_Matrix R);

// All entries back as a list sorted by key (GrB_Matrix_extractTuples).
std::vector<PairCount> matrix_to_pairs(GrB_Matrix M);
