// Merge comparison: the partitioned WHIMP setup (wedge count estimate) with three ways to
// combine the pair counts of all ranks.
//   alltoall       : every pair goes straight to the owner of u (MPI_Alltoall + MPI_Alltoallv)
//   tree           : binomial tree to rank 0 (MPI_Send / MPI_Recv), each step a merge of
//                    two sorted lists; then rank 0 hands each owner its pairs (MPI_Scatterv)
//   tree-graphblas : the same tree, each step a GraphBLAS matrix addition M = M + R
// All three give identical output files for the same seed.
//
//module load compilers/gcc/14.3.0
//module load mpi/openmpi/5.0.10
//make
//mpirun -n 44 ./bin/whimp_tree_merge ../data/livejournal.txt 0.5 20 tree results/lj
//
// Steps:
//   1. rank 0 reads the graph; degrees, center weights, partition into blocks of rows
//   2. MPI_Bcast     n, degrees, partition
//   3. scatter_rows  every rank receives its rows (MPI_Send / MPI_Recv)
//   4. sample wedges at my centers and count each pair
//   5. merge         alltoall | tree | tree-graphblas
//   6. estimate      count / s >= tau
//   7. write         PREFIX.rankR.txt
//   8. summary
#include "common.h"
#include "mpi_common.h"
#include "pairs_graphblas.h"
#include <iostream>
#include <filesystem>
#include <cstdlib>
#include <string>
using namespace std;

// Point-to-point transfer of a whole pair list: the length first (tag 0), then the
// pairs in chunks (tag 1), because one MPI message holds at most INT_MAX elements.
void send_pairs(const vector<PairCount>& pairs, int dest);
vector<PairCount> recv_pairs(int source);

int main(int argc, char** argv) {

    // Initialize the MPI environment
    MPI_Init(&argc, &argv);
    int p, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Read the command line arguments
    if (argc < 6 || argc > 7) {
        if (rank == 0) cerr << "Usage: whimp_tree_merge graph tau s merge[alltoall|tree|tree-graphblas] output_prefix [seed]" << endl;
        MPI_Finalize();
        return 1;
    }
    string graph_file = argv[1];
    double tau = atof(argv[2]);
    double s = atof(argv[3]);
    string merge = argv[4];
    string prefix = argv[5];
    uint64_t seed = argc > 6 ? strtoull(argv[6], nullptr, 10) : 12345;
    if (merge != "alltoall" && merge != "tree" && merge != "tree-graphblas") {
        if (rank == 0) cerr << "merge must be alltoall, tree or tree-graphblas" << endl;
        MPI_Finalize();
        return 1;
    }
    if (merge == "tree-graphblas") graphblas_start(1);

    double start_time = MPI_Wtime(), t;

    // Step 1: rank 0 reads the graph, computes degrees and center weights L_w^2, and
    //         splits the vertices into p contiguous blocks of equal weight.
    t = MPI_Wtime();
    Graph g;
    vector<int> deg;
    vector<int> start(p + 1);
    if (rank == 0) {
        g = read_graph(graph_file);
        deg = degrees(g);
        start = partition_by_weight(center_weights(g, inv_sqrt_degree(deg)), p);
        auto dir = filesystem::path(prefix).parent_path();
        if (!dir.empty()) filesystem::create_directories(dir);
    }
    double time_read = MPI_Wtime() - t;

    // Step 2: every rank needs n, all degrees and the partition.
    MPI_Barrier(MPI_COMM_WORLD);
    t = MPI_Wtime();
    int n = g.n;
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    deg.resize(n);
    MPI_Bcast(deg.data(), n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(start.data(), p + 1, MPI_INT, 0, MPI_COMM_WORLD);
    vector<double> q = inv_sqrt_degree(deg);

    // Step 3: scatter_rows: rank r receives the neighbour lists of its rows (MPI_Send/MPI_Recv).
    Graph mine = scatter_rows(g, deg, start, rank, p);
    g = Graph();
    double time_distribute = MPI_Wtime() - t;

    // Step 4: sample wedges at my centers (s/2 L_w^2 each) and count each pair.
    t = MPI_Wtime();
    WedgeSampler sampler = build_sampler(mine, q);
    mt19937_64 rng(seed + uint64_t(rank));
    SampleStats stats;
    vector<PairCount> pairs = sample_wedges(mine, sampler, 0, mine.nrows, s / 2, nullptr, 0, rng, stats);
    uint64_t pairs_before_merge = pairs.size();
    double time_sampling = MPI_Wtime() - t;

    // Step 5: merge, so that every pair ends on the owner of u with its total count.
    t = MPI_Wtime();
    double time_rounds = 0, time_scatter = 0;
    uint64_t root_pairs = 0;
    if (merge == "alltoall") {
        // pairs are sorted by key = by u = by owner, so the send buffer is grouped by rank.
        vector<int> sendcounts(p, 0), recvcounts(p);
        for (const PairCount& x : pairs) sendcounts[owner_of(start, key_u(x.key))]++;
        MPI_Alltoall(sendcounts.data(), 1, MPI_INT, recvcounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        vector<int> sdispls = displacements(sendcounts), rdispls = displacements(recvcounts);
        vector<PairCount> received(int64_t(rdispls[p - 1]) + recvcounts[p - 1]);
        MPI_Alltoallv(pairs.data(), sendcounts.data(), sdispls.data(), pair_type(),
                      received.data(), recvcounts.data(), rdispls.data(), pair_type(), MPI_COMM_WORLD);
        pairs = merge_counts(received);
    } else {
        // 5a. Binomial tree, rounds step = 1, 2, 4, ...:
        //       rank r with r % (2 step) == step  sends its list to r - step and is done;
        //       rank r with r % (2 step) == 0     receives from r + step (if it exists), merges.
        //     Example p = 4: round 1: 1 -> 0, 3 -> 2; round 2: 2 -> 0. Rank 0 ends with all.
        GrB_Matrix M = nullptr;                  // tree-graphblas: running total as a matrix
        if (merge == "tree-graphblas") {
            M = pairs_to_matrix(pairs, n);
            pairs = vector<PairCount>();
        }
        for (int step = 1; step < p; step *= 2) {
            if (rank % (2 * step) == step) {
                send_pairs(M ? matrix_to_pairs(M) : pairs, rank - step);
                pairs = vector<PairCount>();
                break;
            }
            if (rank % (2 * step) == 0 && rank + step < p) {
                vector<PairCount> theirs = recv_pairs(rank + step);
                if (M) {
                    GrB_Matrix R = pairs_to_matrix(theirs, n);
                    add_into(M, R);              // M = M + R  (GrB_eWiseAdd, PLUS)
                    GrB_Matrix_free(&R);
                } else {
                    pairs = merge_sorted(pairs, theirs);
                }
            }
        }
        if (M) {
            if (rank == 0) pairs = matrix_to_pairs(M);
            GrB_Matrix_free(&M);
        }
        root_pairs = rank == 0 ? pairs.size() : 0;
        MPI_Barrier(MPI_COMM_WORLD);
        time_rounds = MPI_Wtime() - t;

        // 5b. Rank 0 sends every owner its pairs: MPI_Scatter of the counts, MPI_Scatterv
        //     of the pairs (sorted by key, so grouped by owner).
        double ts = MPI_Wtime();
        vector<int> owner_counts(p, 0);
        if (rank == 0)
            for (const PairCount& x : pairs) owner_counts[owner_of(start, key_u(x.key))]++;
        int my_count;
        MPI_Scatter(owner_counts.data(), 1, MPI_INT, &my_count, 1, MPI_INT, 0, MPI_COMM_WORLD);
        vector<int> owner_displs = displacements(owner_counts);
        vector<PairCount> my_pairs(my_count);
        MPI_Scatterv(pairs.data(), owner_counts.data(), owner_displs.data(), pair_type(),
                     my_pairs.data(), my_count, pair_type(), 0, MPI_COMM_WORLD);
        pairs = move(my_pairs);
        time_scatter = MPI_Wtime() - ts;
    }
    double time_exchange = MPI_Wtime() - t;

    // Step 6: estimate = count / s; output pairs with estimate >= tau.
    t = MPI_Wtime();
    vector<Result> results;
    for (const PairCount& x : pairs) {
        double estimate = x.count / s;
        if (estimate >= tau) results.push_back({key_u(x.key), key_v(x.key), estimate});
    }
    double time_select = MPI_Wtime() - t;

    // Step 7: every rank writes its own file.
    t = MPI_Wtime();
    write_results(results, prefix + ".rank" + to_string(rank) + ".txt");
    double time_output = MPI_Wtime() - t;
    double time_total = MPI_Wtime() - start_time;

    // Step 8: summary (collective: every rank calls these in the same order).
    print_value("program", "whimp_tree_merge", rank);
    print_value("layout", "partitioned", rank);
    print_value("select", "wedge", rank);
    print_value("merge", merge, rank);
    print_value("ranks", to_string(p), rank);
    print_value("n", to_string(n), rank);
    print_max("tau", tau, rank);
    print_max("s", s, rank);
    print_sum("samples", stats.samples, rank);
    print_sum("pairs_before_merge", pairs_before_merge, rank);
    print_sum("merge_root_pairs", root_pairs, rank);
    print_sum("candidates", pairs.size(), rank);
    print_sum("pairs", results.size(), rank);
    print_max("read_seconds", time_read, rank);
    print_max("distribute_seconds", time_distribute, rank);
    print_max("sampling_seconds", time_sampling, rank);
    print_max("exchange_seconds", time_exchange, rank);
    print_max("merge_rounds_seconds", time_rounds, rank);
    print_max("merge_scatter_seconds", time_scatter, rank);
    print_max("select_seconds", time_select, rank);
    print_max("output_seconds", time_output, rank);
    print_max("seconds", time_total, rank);
    print_memory(rank);

    if (merge == "tree-graphblas") graphblas_stop();
    MPI_Finalize();
    return 0;
}

const uint64_t CHUNK = uint64_t(1) << 26;      // pairs per message (1 GiB)

void send_pairs(const vector<PairCount>& pairs, int dest) {
    uint64_t size = pairs.size();
    MPI_Send(&size, 1, MPI_UINT64_T, dest, 0, MPI_COMM_WORLD);
    for (uint64_t pos = 0; pos < size; pos += CHUNK)
        MPI_Send(pairs.data() + pos, int(min(CHUNK, size - pos)), pair_type(), dest, 1, MPI_COMM_WORLD);
}

vector<PairCount> recv_pairs(int source) {
    uint64_t size;
    MPI_Recv(&size, 1, MPI_UINT64_T, source, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    vector<PairCount> pairs(size);
    for (uint64_t pos = 0; pos < size; pos += CHUNK)
        MPI_Recv(pairs.data() + pos, int(min(CHUNK, size - pos)), pair_type(), source, 1, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    return pairs;
}
