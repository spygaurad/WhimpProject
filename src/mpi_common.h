#pragma once
// MPI helpers shared by the WHIMP programs. The communication that defines each setup
// (broadcast, scatter, merge, signature allgather, top-B) is written inside the programs;
// only these generic pieces are shared.
#include "common.h"
#include <mpi.h>
#include <string>
#include <vector>

// MPI counts and displacements are ints: stop with a message instead of overflowing.
int to_int(int64_t x);

// displs[r] = counts[0] + ... + counts[r-1]
std::vector<int> displacements(const std::vector<int>& counts);

// One PairCount {key, count} as a single MPI element (MPI_Type_contiguous of 2 uint64).
MPI_Datatype pair_type();

// Collective reductions over MPI_COMM_WORLD (MPI_Allreduce).
uint64_t sum_over_ranks(uint64_t x);
double max_over_ranks(double x);

// Summary lines "name value", printed by rank 0. Collective: every rank calls them in
// the same order. print_sum adds the values of all ranks, print_max takes the largest
// (and, for a "..._seconds" timer, also prints the mean as "..._seconds_mean").
void print_sum(const std::string& name, uint64_t x, int rank);
void print_max(const std::string& name, double x, int rank);
void print_value(const std::string& name, const std::string& value, int rank);

// Fetch the rows of `needed` (sorted, distinct) from the ranks that own them:
//   MPI_Alltoall   how many rows I ask from every rank
//   MPI_Alltoallv  the requested vertex ids
//   MPI_Alltoallv  the neighbour lists (sizes known from the degrees)
RowSet fetch_rows(const Graph& mine, const std::vector<int>& needed, const std::vector<int>& start,
                  const std::vector<int>& deg, int p);

// Give every rank the neighbour lists of its rows start[rank] .. start[rank+1]-1 from the
// full graph on rank 0 (offsets follow from the degrees). Rank 0 sends one MPI_Send per
// rank, the receiver posts one MPI_Recv. This is MPI_Scatterv without its int
// displacements, which overflow past 2^31 entries (Friendster has 3.6 billion).
Graph scatter_rows(const Graph& full, const std::vector<int>& deg, const std::vector<int>& start, int rank, int p);

// Fetch the signatures of `needed` (sorted, distinct) from the ranks that own them, into
// sig (data, ids, pos; the vertices of the previous call are forgotten). my_sigs holds the
// signatures of my rows start[rank] .. start[rank+1]-1, `words` words each.
//   MPI_Alltoall   how many signatures I ask from every rank
//   MPI_Alltoallv  the requested vertex ids
//   MPI_Alltoallv  the signatures (one MPI element = one signature: MPI_Type_contiguous)
void fetch_signatures(const std::vector<uint64_t>& my_sigs, const std::vector<int>& needed,
                      const std::vector<int>& start, int rank, int p, Signatures& sig);

// Peak resident memory (getrusage), printed as peak_mb_rank0, peak_mb_max_rank and
// peak_mb_max_node (sum over the ranks of one node: MPI_Comm_split_type + MPI_Allreduce).
void print_memory(int rank);
