#!/usr/bin/env python3
"""Convert a SNAP edge list (.txt or .txt.gz) into the input format of this project.

Usage: python3 prepare.py com-amazon.ungraph.txt.gz amazon.txt

Output: first line "n m", then m lines "u v" with 0 <= u < v < n.
  - comment lines (#) and self loops are skipped
  - vertex ids are renumbered 0..n-1 in order of first appearance;
    OUTPUT.ids lists "new_id original_id"
  - each undirected edge is written once (duplicates and reversed copies removed)
"""
import gzip
import sys

import numpy as np


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ids = {}
    us, vs = [], []
    opener = gzip.open if src.endswith('.gz') else open
    with opener(src, 'rt') as f:
        for line in f:
            if not line.strip() or line.startswith('#'):
                continue
            a, b = map(int, line.split()[:2])
            if a == b:
                continue
            u = ids.setdefault(a, len(ids))
            v = ids.setdefault(b, len(ids))
            us.append(min(u, v))
            vs.append(max(u, v))

    # Remove duplicate edges: encode (u, v) as one 64-bit key and keep unique keys.
    keys = np.unique((np.array(us, dtype=np.uint64) << np.uint64(32)) | np.array(vs, dtype=np.uint64))
    u = (keys >> np.uint64(32)).astype(np.int64)
    v = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)

    with open(dst, 'w') as f:
        f.write(f'{len(ids)} {len(keys)}\n')
        np.savetxt(f, np.column_stack([u, v]), fmt='%d')
    with open(dst + '.ids', 'w') as f:
        for original, new in ids.items():
            f.write(f'{new} {original}\n')
    print(f'vertices {len(ids)} edges {len(keys)} (removed {len(us) - len(keys)} duplicates)')


if __name__ == '__main__':
    main()
