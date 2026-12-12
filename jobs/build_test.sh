#!/bin/bash
# Build all binaries and run the test suite on a compute node:
#   srun -p small -N1 -n1 -c8 --mem=16G --time=00:30:00 jobs/build_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
module load compilers/gcc/14.3.0 mpi/openmpi/5.0.10
export TMPDIR=/tmp
make clean && make -j8 all graphblas
tests/run_tests.sh
