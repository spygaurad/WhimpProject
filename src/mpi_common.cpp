#include "mpi_common.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <sys/resource.h>
using namespace std;

int to_int(int64_t x) {
    if (x < 0 || x > INT_MAX) throw runtime_error("MPI message too large (count exceeds INT_MAX)");
    return int(x);
}

vector<int> displacements(const vector<int>& counts) {
    vector<int> displs(counts.size(), 0);
    int64_t pos = 0;
    for (size_t r = 0; r < counts.size(); r++) {
        displs[r] = to_int(pos);
        pos += counts[r];
    }
    to_int(pos);
    return displs;
}

MPI_Datatype pair_type() {
    static MPI_Datatype type = MPI_DATATYPE_NULL;
    if (type == MPI_DATATYPE_NULL) {
        MPI_Type_contiguous(2, MPI_UINT64_T, &type);
        MPI_Type_commit(&type);
    }
    return type;
}

uint64_t sum_over_ranks(uint64_t x) {
    uint64_t y;
    MPI_Allreduce(&x, &y, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    return y;
}

double max_over_ranks(double x) {
    double y;
    MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return y;
}

void print_sum(const string& name, uint64_t x, int rank) {
    uint64_t total = sum_over_ranks(x);
    if (rank == 0) cout << name << ' ' << total << endl;
}

// A timer ("..._seconds") also prints its mean over ranks as "..._seconds_mean": max - mean is
// the time ranks spend waiting for the slowest one in the next collective.
void print_max(const string& name, double x, int rank) {
    double largest = max_over_ranks(x);
    if (rank == 0) cout << setprecision(10) << name << ' ' << largest << endl;
    if (name.size() > 8 && name.compare(name.size() - 8, 8, "_seconds") == 0) {
        double sum;
        int ranks;
        MPI_Allreduce(&x, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        if (rank == 0) cout << name << "_mean " << sum / ranks << endl;
    }
}

void print_value(const string& name, const string& value, int rank) {
    if (rank == 0) cout << name << ' ' << value << endl;
}

RowSet fetch_rows(const Graph& mine, const vector<int>& needed, const vector<int>& start,
                  const vector<int>& deg, int p) {
    // 1. Tell every owner how many rows I need from it, then which ones
    //    (needed is sorted, so it is already grouped by owner).
    vector<int> askcounts(p, 0), servecounts(p);
    for (int v : needed) askcounts[owner_of(start, v)]++;
    MPI_Alltoall(askcounts.data(), 1, MPI_INT, servecounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    vector<int> askdispls = displacements(askcounts), servedispls = displacements(servecounts);
    vector<int> requests(int64_t(servedispls[p - 1]) + servecounts[p - 1]);
    MPI_Alltoallv(needed.data(), askcounts.data(), askdispls.data(), MPI_INT,
                  requests.data(), servecounts.data(), servedispls.data(), MPI_INT, MPI_COMM_WORLD);

    // 2. Answer: the requested rows, grouped by the asking rank.
    vector<int> reply, replycounts(p, 0);
    for (int r = 0; r < p; r++) {
        int64_t words = 0;
        for (int k = servedispls[r]; k < servedispls[r] + servecounts[r]; k++) {
            int u = requests[k];
            if (!has_row(mine, u)) throw runtime_error("fetch_rows: asked for a row this rank does not own");
            reply.insert(reply.end(), row_begin(mine, u), row_begin(mine, u) + row_length(mine, u));
            words += row_length(mine, u);
        }
        replycounts[r] = to_int(words);
    }

    // 3. Receive. Every rank knows all degrees, so the sizes need no extra message.
    RowSet rows;
    rows.ids = needed;
    rows.offset.assign(needed.size() + 1, 0);
    vector<int64_t> words_from(p, 0);
    for (size_t i = 0; i < needed.size(); i++) {
        rows.offset[i + 1] = rows.offset[i] + deg[needed[i]];
        words_from[owner_of(start, needed[i])] += deg[needed[i]];
    }
    vector<int> recvcounts(p);
    for (int r = 0; r < p; r++) recvcounts[r] = to_int(words_from[r]);
    rows.nbrs.resize(rows.offset.back());
    vector<int> replydispls = displacements(replycounts), recvdispls = displacements(recvcounts);
    MPI_Alltoallv(reply.data(), replycounts.data(), replydispls.data(), MPI_INT,
                  rows.nbrs.data(), recvcounts.data(), recvdispls.data(), MPI_INT, MPI_COMM_WORLD);
    return rows;
}

Graph scatter_rows(const Graph& full, const vector<int>& deg, const vector<int>& start, int rank, int p) {
    Graph mine = empty_block(deg, start[rank], start[rank + 1]);
    if (rank == 0) {
        for (int r = 1; r < p; r++) {
            int64_t begin = full.offset[start[r]], count = full.offset[start[r + 1]] - begin;
            MPI_Send(full.nbrs.data() + begin, to_int(count), MPI_INT, r, 0, MPI_COMM_WORLD);
        }
        copy(full.nbrs.begin(), full.nbrs.begin() + mine.nbrs.size(), mine.nbrs.begin());
    } else {
        MPI_Recv(mine.nbrs.data(), to_int(mine.nbrs.size()), MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    return mine;
}

void fetch_signatures(const vector<uint64_t>& my_sigs, const vector<int>& needed,
                      const vector<int>& start, int rank, int p, Signatures& sig) {
    int words = sig.words;
    MPI_Datatype one_sig;
    MPI_Type_contiguous(words, MPI_UINT64_T, &one_sig);
    MPI_Type_commit(&one_sig);

    // 1. Ask every owner for the signatures I need (needed is sorted: grouped by owner).
    vector<int> askcounts(p, 0), servecounts(p);
    for (int v : needed) askcounts[owner_of(start, v)]++;
    MPI_Alltoall(askcounts.data(), 1, MPI_INT, servecounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    vector<int> askdispls = displacements(askcounts), servedispls = displacements(servecounts);
    vector<int> requests(int64_t(servedispls[p - 1]) + servecounts[p - 1]);
    MPI_Alltoallv(needed.data(), askcounts.data(), askdispls.data(), MPI_INT,
                  requests.data(), servecounts.data(), servedispls.data(), MPI_INT, MPI_COMM_WORLD);

    // 2. Answer with my signatures, in the order they were asked for.
    vector<uint64_t> reply(requests.size() * words);
    for (size_t k = 0; k < requests.size(); k++) {
        int u = requests[k];
        if (u < start[rank] || u >= start[rank + 1]) throw runtime_error("fetch_signatures: not my vertex");
        copy(my_sigs.begin() + int64_t(u - start[rank]) * words,
             my_sigs.begin() + int64_t(u - start[rank] + 1) * words, reply.begin() + int64_t(k) * words);
    }

    // 3. Receive into sig, in the order of `needed`, and index them by vertex.
    for (int u : sig.ids) sig.pos[u] = -1;
    if (sig.pos.empty()) sig.pos.assign(start[p], -1);
    sig.ids = needed;
    sig.data.assign(needed.size() * words, 0);
    MPI_Alltoallv(reply.data(), servecounts.data(), servedispls.data(), one_sig,
                  sig.data.data(), askcounts.data(), askdispls.data(), one_sig, MPI_COMM_WORLD);
    for (size_t i = 0; i < needed.size(); i++) sig.pos[needed[i]] = int(i);
    MPI_Type_free(&one_sig);
}

void print_memory(int rank) {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    double mine = usage.ru_maxrss / 1024.0;          // Linux reports KB
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    double node_sum;
    MPI_Allreduce(&mine, &node_sum, 1, MPI_DOUBLE, MPI_SUM, node);
    MPI_Comm_free(&node);
    print_max("peak_mb_rank0", rank == 0 ? mine : 0.0, rank);
    print_max("peak_mb_max_rank", mine, rank);
    print_max("peak_mb_max_node", node_sum, rank);
}
