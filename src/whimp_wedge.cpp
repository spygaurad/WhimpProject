// WHIMP with the wedge count only (no SimHash, no exact check).
// The number of times a pair is sampled estimates its cosine: E[count] = s cos(u,v), so
// estimate = count / s. Output every pair with estimate >= tau. This is the "C = A*A
// path counts already give a probability estimate" setup: the only communication after
// sampling is the merge of the counts (partitioned layout).
//
//module load compilers/gcc/14.3.0
//module load mpi/openmpi/5.0.10
//make
//mpirun -n 44 ./bin/whimp_wedge ../data/livejournal.txt 0.5 40 broadcast results/lj
//
// Parallel setup (layout argument):
//   broadcast   : every rank gets the whole graph (MPI_Bcast). Rank r samples paths
//                 u -> w -> v (v > u) from its own rows u, so each pair is made on the
//                 rank that owns u: no merge.
//   partitioned : every rank gets only its rows (scatter_rows: MPI_Send/MPI_Recv) and samples wedges at its
//                 own centers w. A pair can be made on any rank: merge (MPI_Alltoallv).
//   hybrid      : own rows (scatter_rows: MPI_Send/MPI_Recv) plus the rows of their neighbours (halo,
//                 fetched once). Enough for path sampling: no merge, less memory.
// s = expected count of a pair with cosine 1 (E[count] = s cos) in every layout.
//
// Steps:
//   1. rank 0 reads the graph; degrees, row weights, partition into blocks of rows
//   2. MPI_Bcast   n, degrees, Z, partition
//   3. distribute  broadcast: MPI_Bcast | partitioned: scatter_rows | hybrid: scatter_rows + halo
//   4. sample my rows and count how often each pair was drawn
//   5. merge       MPI_Alltoall + MPI_Alltoallv (partitioned only)
//   6. estimate    count / s >= tau (local)
//   7. write       PREFIX.rankR.txt: "u v estimate"
//   8. summary     MPI_Allreduce, rank 0 prints
#include "common.h"
#include "mpi_common.h"
#include <iostream>
#include <filesystem>
#include <algorithm>
#include <cstdlib>
#include <string>
using namespace std;

int main(int argc, char** argv) {

    // Initialize the MPI environment
    MPI_Init(&argc, &argv);
    int p, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Read the command line arguments
    if (argc < 6 || argc > 7) {
        if (rank == 0)
            cerr << "Usage: whimp_wedge graph tau s layout[broadcast|partitioned|hybrid] output_prefix [seed]" << endl;
        MPI_Finalize();
        return 1;
    }
    string graph_file = argv[1];
    double tau = atof(argv[2]);
    double s = atof(argv[3]);
    string layout = argv[4];
    string prefix = argv[5];
    uint64_t seed = argc > 6 ? strtoull(argv[6], nullptr, 10) : 12345;
    if (layout != "broadcast" && layout != "partitioned" && layout != "hybrid") {
        if (rank == 0) cerr << "layout must be broadcast, partitioned or hybrid" << endl;
        MPI_Finalize();
        return 1;
    }
    bool path = layout != "partitioned";        // path sampling: no merge needed

    double start_time = MPI_Wtime(), t;

    // Step 1: rank 0 reads the graph, computes the degrees, the sampling weight of every
    //         row (path: R_u, wedge: L_w^2) and splits the vertices into p contiguous
    //         blocks of equal weight. Rank r owns vertices start[r] .. start[r+1]-1.
    t = MPI_Wtime();
    Graph g;
    vector<int> deg;
    vector<int> start(p + 1);
    double Z = 0, time_weights = 0;
    if (rank == 0) {
        g = read_graph(graph_file);
        double tw = MPI_Wtime();
        deg = degrees(g);
        vector<double> q0 = inv_sqrt_degree(deg);
        vector<double> weight = path ? path_weights(g, build_sampler(g, q0), q0, 0, g.n) : center_weights(g, q0);
        for (double w : weight) Z += w;
        start = partition_by_weight(weight, p);
        time_weights = MPI_Wtime() - tw;
        auto dir = filesystem::path(prefix).parent_path();
        if (!dir.empty()) filesystem::create_directories(dir);
    }
    double time_read = MPI_Wtime() - t - time_weights;

    // Step 2: every rank needs n, all degrees (for q = 1/sqrt(deg)), Z and the partition.
    MPI_Barrier(MPI_COMM_WORLD);                 // the other ranks wait here for rank 0
    t = MPI_Wtime();
    int n = g.n;
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    deg.resize(n);
    MPI_Bcast(deg.data(), n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&Z, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(start.data(), p + 1, MPI_INT, 0, MPI_COMM_WORLD);
    vector<double> q = inv_sqrt_degree(deg);

    // Step 3: distribute the adjacency rows. The row offsets follow from the degrees,
    //         so only the neighbour lists are sent.
    Graph mine;                                  // the rows this rank holds
    if (layout == "broadcast") {
        // MPI_Bcast: every rank receives every neighbour list.
        if (rank != 0) g = empty_block(deg, 0, n);
        MPI_Bcast(g.nbrs.data(), to_int(g.nbrs.size()), MPI_INT, 0, MPI_COMM_WORLD);
        mine = move(g);
    } else {
        // scatter_rows: rank r receives the neighbour lists of its rows (one contiguous
        // piece; MPI_Send / MPI_Recv, as MPI_Scatterv's int displacements overflow on Friendster).
        mine = scatter_rows(g, deg, start, rank, p);
        g = Graph();                             // rank 0 frees its full copy
        if (layout == "hybrid") {
            // Halo: the rows of every neighbour of my rows, fetched once from their owners
            // (fetch_rows: MPI_Alltoall + 2 MPI_Alltoallv).
            RowSet halo = fetch_rows(mine, outside_neighbours(mine, start[rank], start[rank + 1]), start, deg, p);
            mine = graph_with_halo(mine, halo);
        }
    }
    double time_distribute = MPI_Wtime() - t;

    // Step 4: sample my rows (local work, no communication) and count each pair.
    t = MPI_Wtime();
    WedgeSampler sampler = build_sampler(mine, q);
    mt19937_64 rng(seed + uint64_t(rank));
    SampleStats stats;
    vector<PairCount> pairs = path
        ? sample_paths(mine, sampler, q, start[rank], start[rank + 1], s, nullptr, 0, rng, stats)
        : sample_wedges(mine, sampler, start[rank] - mine.first, start[rank + 1] - mine.first, s / 2,
                        nullptr, 0, rng, stats);
    uint64_t pairs_before_merge = pairs.size();
    double time_sampling = MPI_Wtime() - t;

    // Step 5 (partitioned only): send every pair to the owner of its smaller vertex u and
    //         add up the counts of equal pairs. With path sampling they are already there.
    t = MPI_Wtime();
    if (!path) {
        // pairs are sorted by key = by u = by owner, so the send buffer is grouped by rank.
        vector<int> sendcounts(p, 0), recvcounts(p);
        for (const PairCount& x : pairs) sendcounts[owner_of(start, key_u(x.key))]++;
        MPI_Alltoall(sendcounts.data(), 1, MPI_INT, recvcounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        vector<int> sdispls = displacements(sendcounts), rdispls = displacements(recvcounts);
        vector<PairCount> received(int64_t(rdispls[p - 1]) + recvcounts[p - 1]);
        MPI_Alltoallv(pairs.data(), sendcounts.data(), sdispls.data(), pair_type(),
                      received.data(), recvcounts.data(), rdispls.data(), pair_type(), MPI_COMM_WORLD);
        pairs = merge_counts(received);          // the same pair can arrive from several ranks
    }
    double time_exchange = MPI_Wtime() - t;

    // Step 6: the estimate count / s decides (local work, no communication).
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
    print_value("program", "whimp_wedge", rank);
    print_value("layout", layout, rank);
    print_value("select", "wedge", rank);
    print_value("merge", path ? "none" : "alltoall", rank);
    print_value("ranks", to_string(p), rank);
    print_value("n", to_string(n), rank);
    print_max("tau", tau, rank);
    print_max("s", s, rank);
    print_max("Z", Z, rank);
    print_sum("samples", stats.samples, rank);
    print_max("samples_max_rank", double(stats.samples), rank);
    print_sum("self_pairs", stats.self_pairs, rank);
    print_sum("pairs_before_merge", pairs_before_merge, rank);
    print_sum("candidates", pairs.size(), rank);
    print_sum("pairs", results.size(), rank);
    print_sum("stored_adjacency", mine.nbrs.size(), rank);
    print_max("read_seconds", time_read, rank);
    print_max("weights_seconds", time_weights, rank);
    print_max("distribute_seconds", time_distribute, rank);
    print_max("sampling_seconds", time_sampling, rank);
    print_max("exchange_seconds", time_exchange, rank);
    print_max("select_seconds", time_select, rank);
    print_max("output_seconds", time_output, rank);
    print_max("seconds", time_total, rank);
    print_memory(rank);

    MPI_Finalize();
    return 0;
}
