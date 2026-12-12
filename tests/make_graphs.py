#!/usr/bin/env python3
"""Write small test graphs ("n m" header, then "u v" edges) into a directory.

Usage: python3 tests/make_graphs.py OUTDIR
"""
import random
import sys


def write(path, n, edges):
    edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    with open(path, 'w') as f:
        f.write(f'{n} {len(edges)}\n')
        for u, v in edges:
            f.write(f'{u} {v}\n')


def random_graph(n, m, seed):
    rng = random.Random(seed)
    edges = set()
    while len(edges) < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    return edges


def community_graph(groups, size, p_in, noise, seed):
    """Dense groups (many similar pairs, intra-group cosines around 0.35) plus random noise edges."""
    rng = random.Random(seed)
    n = groups * size
    edges = set()
    for g in range(groups):
        members = range(g * size, (g + 1) * size)
        for u in members:
            for v in members:
                if u < v and rng.random() < p_in:
                    edges.add((u, v))
    edges |= random_graph(n, noise, seed + 1)
    return n, edges


def main():
    out = sys.argv[1]
    write(f'{out}/toy.txt', 4, [(0, 2), (0, 3), (1, 2), (1, 3)])
    # Star 0 with 10 leaves, a triangle 10-11-12 through leaf 10, isolated vertices 13 and 14.
    skew = [(0, i) for i in range(1, 11)] + [(10, 11), (11, 12), (10, 12)]
    write(f'{out}/skew.txt', 15, skew)
    write(f'{out}/path.txt', 6, [(i, i + 1) for i in range(5)])
    write(f'{out}/empty.txt', 3, [])
    write(f'{out}/random_small.txt', 80, random_graph(80, 240, 1))
    n, edges = community_graph(groups=60, size=20, p_in=0.45, noise=1200, seed=2)
    write(f'{out}/community.txt', n, edges)


if __name__ == '__main__':
    main()
