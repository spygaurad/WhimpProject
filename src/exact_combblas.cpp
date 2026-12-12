// Exact all-pairs cosine similarity with CombBLAS: distributed sparse matrix
// multiplication (SpGEMM) on a square 2D grid of MPI ranks (p = 1, 4, 9, 16, 36, 64, 81 ...).
// The distributed exact reference that WHIMP is compared with on several nodes.
//
//module load compilers/gcc/14.3.0
//module load mpi/openmpi/5.0.10
//make combblas                         (CombBLAS installed in $HOME/opt/combblas)
//scripts/to_mtx.sh ../data/amazon.txt  (once: writes ../data/amazon.mtx)
//mpirun -n 16 ./bin/exact_combblas ../data/amazon.mtx 0.5 results/amazon-combblas
//
//   Lq = D^-1/2 A      (scale row u by q_u = 1/sqrt(deg u))
//   Rq = A D^-1/2      (scale column v by q_v)
//   C  = Lq * Rq       C(u,v) = q_u (A*A)(u,v) q_v = cos(u,v)
// MemEfficientSpGEMM forms C in `phases` column slices and drops every entry below the
// threshold (just under tau) slice by slice, so the full A*A is never stored at once.
// Every rank writes its pairs u < v with cos >= tau to PREFIX.rankR.txt. The test is
// cos >= tau (1 - 1e-12): the scaled product can round just below a cosine that is exactly
// tau, and a cosine truly below tau is far more than 1e-12 below it (see exact_graphblas.cpp).
#include <mpi.h>
#include <sys/resource.h>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <string>
#include "CombBLAS/CombBLAS.h"
using namespace std;
using namespace combblas;

typedef SpDCCols<int64_t, double> DER;
typedef SpParMat<int64_t, double, DER> Matrix;
typedef FullyDistVec<int64_t, double> Vector;

double max_over_ranks(double x) {
    double y;
    MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return y;
}

// Write the local entries of C with global row < column and value >= tau; return the count.
// Rank (i,j) of the grid stores rows i*m/rows .. and columns j*n/cols .. (the last block
// takes the remainder), as in CombBLAS's GetPlaceInGlobalGrid.
int64_t write_upper(Matrix& C, double tau, const string& path) {
    shared_ptr<CommGrid> grid = C.getcommgrid();
    int64_t row_offset = grid->GetRankInProcCol() * (C.getnrow() / grid->GetGridRows());
    int64_t col_offset = grid->GetRankInProcRow() * (C.getncol() / grid->GetGridCols());
    ofstream out(path);
    if (!out) throw runtime_error("cannot open " + path);
    out << setprecision(12);
    int64_t written = 0;
    DER* local = C.seqptr();
    for (auto col = local->begcol(); col != local->endcol(); ++col)
        for (auto nz = local->begnz(col); nz != local->endnz(col); ++nz) {
            int64_t u = nz.rowid() + row_offset, v = col.colid() + col_offset;
            if (u < v && nz.value() >= tau * (1 - 1e-12)) {
                out << u << ' ' << v << ' ' << nz.value() << '\n';
                written++;
            }
        }
    return written;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    int p, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (argc < 4 || argc > 5) {
        if (rank == 0) cerr << "Usage: exact_combblas graph.mtx tau output_prefix [phases]" << endl;
        MPI_Finalize();
        return 1;
    }
    string mtx = argv[1], prefix = argv[3];
    double tau = atof(argv[2]);
    int phases = argc > 4 ? atoi(argv[4]) : 1;
    {
        double start = MPI_Wtime(), t = start;
        shared_ptr<CommGrid> grid(new CommGrid(MPI_COMM_WORLD, 0, 0));   // aborts unless p is a square

        // 1. Read the 0/1 symmetric adjacency matrix (MatrixMarket, read in parallel).
        Matrix A(grid);
        A.ParallelReadMM(mtx, true, maximum<double>());
        double time_read = MPI_Wtime() - t;

        // 2. q = 1/sqrt(degree), then the two scaled copies of A.
        t = MPI_Wtime();
        Vector q = A.Reduce(Row, plus<double>(), 0.0);
        q.Apply([](double d) { return d > 0 ? 1.0 / sqrt(d) : 0.0; });
        Matrix Lq(A), Rq(A);
        Lq.DimApply(Row, q, multiplies<double>());
        Rq.DimApply(Column, q, multiplies<double>());
        int64_t n = A.getnrow(), nnz = A.getnnz();
        A.FreeMemory();
        double time_scale = MPI_Wtime() - t;

        // 3. C = Lq * Rq with pruning below tau (no selection, no recovery).
        t = MPI_Wtime();
        double threshold = tau * (1 - 1e-9);
        Matrix C = MemEfficientSpGEMM<PlusTimesSRing<double, double>, double, DER>(
            Lq, Rq, phases, threshold, int64_t(0), int64_t(0), 0.0, 1, 1, int64_t(0));
        double time_spgemm = MPI_Wtime() - t;

        // 4. Every rank writes its part of the upper triangle.
        t = MPI_Wtime();
        int64_t mine = write_upper(C, tau, prefix + ".rank" + to_string(rank) + ".txt"), pairs;
        MPI_Allreduce(&mine, &pairs, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        double time_output = MPI_Wtime() - t;
        double total = MPI_Wtime() - start;

        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        double peak_mb = max_over_ranks(ru.ru_maxrss / 1024.0);
        double t_read = max_over_ranks(time_read), t_scale = max_over_ranks(time_scale);
        double t_spgemm = max_over_ranks(time_spgemm), t_out = max_over_ranks(time_output);
        double t_total = max_over_ranks(total);
        if (rank == 0)
            cout << setprecision(10) << "ranks " << p << "\nn " << n << "\nnnz " << nnz << "\ntau " << tau
                 << "\nphases " << phases << "\npairs " << pairs << "\nread_seconds " << t_read
                 << "\nscale_seconds " << t_scale << "\nspgemm_seconds " << t_spgemm
                 << "\noutput_seconds " << t_out << "\nseconds " << t_total
                 << "\ncompute_seconds " << t_scale + t_spgemm << "\npeak_mb_max_rank " << peak_mb << endl;
    }
    MPI_Finalize();
    return 0;
}
