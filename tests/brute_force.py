#!/usr/bin/env python3
"""Independent reference for small graphs: cosine of every pair from Python sets.

Usage: python3 tests/brute_force.py GRAPH TAU OUTPUT
"""
import math
import sys


def main():
    path, tau, output = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    with open(path) as f:
        n, m = map(int, f.readline().split())
        adj = [set() for _ in range(n)]
        for _ in range(m):
            u, v = map(int, f.readline().split())
            adj[u].add(v)
            adj[v].add(u)
    with open(output, 'w') as out:
        for u in range(n):
            for v in range(u + 1, n):
                if adj[u] and adj[v]:
                    c = len(adj[u] & adj[v]) / math.sqrt(len(adj[u]) * len(adj[v]))
                    if c >= tau:
                        out.write(f'{u} {v} {c:.12g}\n')


if __name__ == '__main__':
    main()
