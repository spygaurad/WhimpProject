// WHIMP as in the paper (Sharma, Seshadhri, Goel: "When hashes met wedges"):
// wedge sampling + SimHash. Every vertex gets a `bits`-bit SimHash signature (Gaussian
// hyperplanes); a sampled pair is kept only if its SimHash estimate cos(pi * hamming / bits)
// is >= sigma (default tau), and each kept pair is output once with that estimate. No rows
// are fetched: the signatures replace the exact check, and the filter drops most samples
// before the merge.
//
//module load compilers/gcc/14.3.0
//module load mpi/openmpi/5.0.10
//make
//mpirun -n 44 ./bin/whimp_paper ../data/livejournal.txt 0.4 300 partitioned results/lj 8192
//
// Parallel setup (layout argument):
//   partitioned : THE PAPER'S SETUP. Every rank gets only its rows (scatter_rows) and samples
//                 wedges at its own centers w. Both endpoints of a wedge are neighbours of
//                 w, so a rank needs only the signatures of its rows' neighbours: it fetches
//                 them from their owners (the paper's sketch shuffle), in batches of rows
//                 whose signatures fit in sketch_mb MB. A pair can be made on any rank:
//                 the pairs go to the owner of u and duplicates are dropped (MPI_Alltoallv).
//   broadcast   : every rank gets the whole graph (MPI_Bcast) and samples paths
//                 u -> w -> v (v > u) from its own rows u: no merge. v is two hops away,
//                 so it needs (almost) every signature: MPI_Allgatherv of all n.
//   hybrid      : own rows (scatter_rows) plus the rows of their neighbours (halo, fetched
//                 once); path sampling as broadcast, all n signatures (MPI_Allgatherv).
// s = expected count of a pair with cosine 1 (E[count] = s cos) in every layout. The paper's
// s counts ordered pairs (u,v) and (v,u), so its s = 150 is our s = 300.
//
// Steps:
//   1. rank 0 reads the graph; degrees, row weights, partition into blocks of rows
//   2. MPI_Bcast      n, degrees, Z, partition
//   3. distribute     broadcast: MPI_Bcast | partitioned: scatter_rows | hybrid: scatter_rows + halo
//   4+5. signatures and sampling
//        broadcast, hybrid: sign my rows, MPI_Allgatherv (all n), sample my rows
//        partitioned      : sign my rows; for every batch of my rows: fetch_signatures of
//                           their neighbours (MPI_Alltoall + 2 MPI_Alltoallv), sample them
//        A sample is kept only if its SimHash estimate >= sigma; every kept pair keeps its
//        Hamming distance (from here on in the count field), so no signature is needed later.
//   6. merge          MPI_Alltoall + MPI_Alltoallv, drop duplicates (partitioned only)
//   7. output value   cos(pi * hamming / bits) of every kept pair (local)
//   8. write          PREFIX.rankR.txt: "u v estimate"
//   9. summary        MPI_Allreduce, rank 0 prints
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
    if (argc < 7 || argc > 10) {
        if (rank == 0)
            cerr << "Usage: whimp_paper graph tau s layout[broadcast|partitioned|hybrid] output_prefix bits"
                    " [seed [sigma [sketch_mb]]]" << endl;
        MPI_Finalize();
        return 1;
    }
    string graph_file = argv[1];
    double tau = atof(argv[2]);
    double s = atof(argv[3]);
    string layout = argv[4];
    string prefix = argv[5];
    int bits = atoi(argv[6]);
    uint64_t seed = argc > 7 ? strtoull(argv[7], nullptr, 10) : 12345;
    double sigma = argc > 8 ? atof(argv[8]) : tau;          // filter threshold (paper: tau or tau/2)
    double sketch_mb = argc > 9 ? atof(argv[9]) : 1024;     // partitioned: signature memory per batch
    if (bits <= 0 || bits % 64 != 0) {
        if (rank == 0) cerr << "bits must be a positive multiple of 64" << endl;
        MPI_Finalize();
        return 1;
    }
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

    // Step 4: SimHash signatures of my rows (local work). Rows give the same signature on
    //         every rank, so a signature can be computed by the owner and sent anywhere.
    t = MPI_Wtime();
    int words = bits / 64;
    vector<uint64_t> my_sigs(int64_t(start[rank + 1] - start[rank]) * words);
    for (int u = start[rank]; u < start[rank + 1]; u++)
        simhash_row(row_begin(mine, u), row_length(mine, u), words, my_sigs.data() + int64_t(u - start[rank]) * words);
    Signatures sig;
    sig.words = words;
    double time_signatures = MPI_Wtime() - t, time_fetch = 0, time_sampling = 0;

    // Step 5: sample my rows and keep a sample only if its SimHash estimate is >= sigma
    //         (the WHIMP filter). Each kept pair stores its Hamming distance in `count`.
    WedgeSampler sampler = build_sampler(mine, q);
    mt19937_64 rng(seed + uint64_t(rank));
    SampleStats stats;
    vector<PairCount> pairs;
    uint64_t fetched = 0;
    int batches = 1;
    if (path) {
        // MPI_Allgatherv: every rank holds the signatures of all n vertices.
        t = MPI_Wtime();
        vector<int> sigcounts(p), sigdispls(p);
        for (int r = 0; r < p; r++) {
            sigcounts[r] = to_int(int64_t(start[r + 1] - start[r]) * words);
            sigdispls[r] = to_int(int64_t(start[r]) * words);
        }
        sig.data.resize(int64_t(n) * words);
        MPI_Allgatherv(my_sigs.data(), sigcounts[rank], MPI_UINT64_T,
                       sig.data.data(), sigcounts.data(), sigdispls.data(), MPI_UINT64_T, MPI_COMM_WORLD);
        time_fetch += MPI_Wtime() - t;

        t = MPI_Wtime();
        pairs = sample_paths(mine, sampler, q, start[rank], start[rank + 1], s, &sig, sigma, rng, stats);
        for (PairCount& x : pairs) x.count = simhash_distance(sig, key_u(x.key), key_v(x.key));
        time_sampling += MPI_Wtime() - t;
    } else {
        // Cut my rows into batches whose neighbour lists have at most per_batch entries, an
        // upper bound on the signatures a batch needs (a heavier single row is its own batch).
        int64_t per_batch = max<int64_t>(1, int64_t(sketch_mb * 1048576.0 / (8.0 * words)));
        vector<int> cuts = {start[rank]};
        int64_t entries = 0;
        for (int u = start[rank]; u < start[rank + 1]; u++) {
            if (entries > 0 && entries + deg[u] > per_batch) { cuts.push_back(u); entries = 0; }
            entries += deg[u];
        }
        cuts.push_back(start[rank + 1]);
        int my_batches = int(cuts.size()) - 1;
        // fetch_signatures is collective: every rank takes part in the same number of rounds.
        MPI_Allreduce(&my_batches, &batches, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        for (int b = 0; b < batches; b++) {
            int first = b < my_batches ? cuts[b] : start[rank + 1];
            int last = b < my_batches ? cuts[b + 1] : start[rank + 1];

            // The signatures this batch needs: every neighbour of its rows (both endpoints of
            // a wedge are neighbours of the center), fetched from their owners.
            t = MPI_Wtime();
            vector<int> needed(row_begin(mine, first), row_begin(mine, first) +
                               (mine.offset[last - mine.first] - mine.offset[first - mine.first]));
            sort(needed.begin(), needed.end());
            needed.erase(unique(needed.begin(), needed.end()), needed.end());
            fetch_signatures(my_sigs, needed, start, rank, p, sig);
            fetched += needed.size();
            time_fetch += MPI_Wtime() - t;      // includes waiting for ranks still sampling

            // Sample the centers of this batch (the same random stream as one call for all rows).
            t = MPI_Wtime();
            vector<PairCount> part = sample_wedges(mine, sampler, first - mine.first, last - mine.first, s / 2,
                                                   &sig, sigma, rng, stats);
            for (PairCount& x : part) x.count = simhash_distance(sig, key_u(x.key), key_v(x.key));
            pairs.insert(pairs.end(), part.begin(), part.end());
            time_sampling += MPI_Wtime() - t;
        }
        sig = Signatures();                      // not needed any more
        pairs = unique_pairs(pairs);             // a pair can come from centers in several batches
    }
    uint64_t pairs_before_merge = pairs.size();

    // Step 6 (partitioned only): send every pair to the owner of its smaller vertex u and drop
    //         duplicates (the paper's dedup; all copies carry the same Hamming distance).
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
        pairs = unique_pairs(received);          // the same pair can arrive from several ranks
    }
    double time_exchange = MPI_Wtime() - t;

    // Step 7: every remaining pair passed the filter; output its SimHash estimate.
    t = MPI_Wtime();
    vector<Result> results;
    for (const PairCount& x : pairs)
        results.push_back({key_u(x.key), key_v(x.key), simhash_cosine_from_distance(int(x.count), words)});
    double time_select = MPI_Wtime() - t;

    // Step 8: every rank writes its own file.
    t = MPI_Wtime();
    write_results(results, prefix + ".rank" + to_string(rank) + ".txt");
    double time_output = MPI_Wtime() - t;
    double time_total = MPI_Wtime() - start_time;

    // Step 9: summary (collective: every rank calls these in the same order).
    print_value("program", "whimp_paper", rank);
    print_value("layout", layout, rank);
    print_value("select", "paper", rank);
    print_value("bits", to_string(bits), rank);
    print_value("merge", path ? "none" : "alltoall", rank);
    print_value("ranks", to_string(p), rank);
    print_value("n", to_string(n), rank);
    print_max("tau", tau, rank);
    print_max("sigma", sigma, rank);
    print_max("sketch_mb", path ? 0 : sketch_mb, rank);
    print_max("sketch_batches", batches, rank);
    print_sum("signatures_fetched", fetched, rank);
    print_max("s", s, rank);
    print_max("Z", Z, rank);
    print_sum("samples", stats.samples, rank);
    print_max("samples_max_rank", double(stats.samples), rank);
    print_sum("self_pairs", stats.self_pairs, rank);
    print_sum("simhash_rejected", stats.rejected, rank);
    print_sum("pairs_before_merge", pairs_before_merge, rank);
    print_sum("candidates", pairs.size(), rank);
    print_sum("pairs", results.size(), rank);
    print_sum("stored_adjacency", mine.nbrs.size(), rank);
    print_max("read_seconds", time_read, rank);
    print_max("weights_seconds", time_weights, rank);
    print_max("distribute_seconds", time_distribute, rank);
    print_max("signature_seconds", time_signatures, rank);       // computing my rows' signatures
    print_max("sketch_fetch_seconds", time_fetch, rank);         // getting other ranks' signatures
    print_max("sampling_seconds", time_sampling, rank);
    print_max("exchange_seconds", time_exchange, rank);
    print_max("select_seconds", time_select, rank);
    print_max("output_seconds", time_output, rank);
    print_max("seconds", time_total, rank);
    print_memory(rank);

    MPI_Finalize();
    return 0;
}
