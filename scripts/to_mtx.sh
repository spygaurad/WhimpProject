#!/bin/bash
# Convert a prepared edge list (first line "n m", then "u v", 0-based, each edge once)
# to a symmetric 0/1 MatrixMarket file for CombBLAS: GRAPH.txt -> GRAPH.mtx (1-based,
# lower triangle). Usage: scripts/to_mtx.sh ../data/amazon.txt
set -euo pipefail
IN=$1; OUT=${IN%.txt}.mtx
awk 'NR == 1 { print "%%MatrixMarket matrix coordinate pattern symmetric"; print $1, $1, $2; next }
     { if ($1 > $2) print $1 + 1, $2 + 1; else print $2 + 1, $1 + 1 }' "$IN" > "$OUT"
echo "wrote $OUT"
