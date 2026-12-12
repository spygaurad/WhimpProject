# module load compilers/gcc/14.3.0
# module load mpi/openmpi/5.0.10
# make            -> bin/whimp_wedge bin/whimp_budget bin/whimp_paper bin/exact bin/test_serial
#                    bin/exact_sample bin/eval_sample bin/cap_degree
# make graphblas  -> bin/exact_graphblas  (needs SuiteSparse:GraphBLAS, GB_ROOT)
CXX      = g++
MPICXX   = mpic++
CXXFLAGS = -O3 -std=c++17 -Wall -Isrc

# SuiteSparse:GraphBLAS prefix (DEAC has no module): conda create -p $HOME/opt/graphblas graphblas=10.5
GB_ROOT  ?= $(HOME)/opt/graphblas
GB_FLAGS  = -I$(GB_ROOT)/include/suitesparse -L$(GB_ROOT)/lib -Wl,-rpath,$(GB_ROOT)/lib -lgraphblas

COMMON   = src/common.cpp
MPI_COMMON = src/mpi_common.cpp
HEADERS  = $(wildcard src/*.h)

# BIN=bin-dev builds elsewhere (e.g. while jobs are still running the binaries in bin/)
BIN ?= bin
WHIMP = $(BIN)/whimp_wedge $(BIN)/whimp_budget $(BIN)/whimp_paper

.PHONY: all graphblas test clean
all: $(WHIMP) $(BIN)/exact $(BIN)/test_serial $(BIN)/exact_sample $(BIN)/eval_sample $(BIN)/cap_degree
graphblas: $(BIN)/exact_graphblas

$(BIN):
	mkdir -p $(BIN)

# One program per WHIMP setup: src/whimp_<name>.cpp + the shared helpers.
$(BIN)/whimp_wedge $(BIN)/whimp_budget $(BIN)/whimp_paper: $(BIN)/whimp_%: src/whimp_%.cpp $(COMMON) $(MPI_COMMON) $(HEADERS) | $(BIN)
	$(MPICXX) $(CXXFLAGS) $< $(COMMON) $(MPI_COMMON) -o $@

$(BIN)/exact: src/exact.cpp $(COMMON) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) src/exact.cpp $(COMMON) -o $@

# Paper-style evaluation: exact answers for a stratified vertex sample (OpenMP), its scorer,
# and the degree cap applied to an input file.
$(BIN)/exact_sample: src/exact_sample.cpp $(COMMON) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -fopenmp src/exact_sample.cpp $(COMMON) -o $@

$(BIN)/eval_sample: src/eval_sample.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) src/eval_sample.cpp -o $@

$(BIN)/cap_degree: src/cap_degree.cpp $(COMMON) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) src/cap_degree.cpp $(COMMON) -o $@

$(BIN)/exact_graphblas: src/exact_graphblas.cpp $(COMMON) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) src/exact_graphblas.cpp $(COMMON) $(GB_FLAGS) -o $@

$(BIN)/test_serial: tests/test_serial.cpp $(COMMON) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) tests/test_serial.cpp $(COMMON) -o $@

test: all
	BIN=$(BIN) tests/run_tests.sh

clean:
	rm -rf $(BIN)
