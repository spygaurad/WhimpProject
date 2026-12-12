#!/usr/bin/env python3
"""Compare a result with the exact answer.

Usage: python3 tests/compare.py EXACT RESULT [--equal | --subset | --report] [--tau T]
  EXACT, RESULT : a file, or a prefix whose files are PREFIX.rank0.txt, PREFIX.rank1.txt, ...
                  Lines are "u v value [anything]" (value = exact cosine or an estimate).
  --equal       : exit 1 unless both hold the same pairs with the same cosines (1e-9)
  --subset      : exit 1 unless every reported pair is exact with the right cosine (nbudget)
  --report      : only print recall / precision (estimates: wedge, simhash); exit 0
  --tau T       : keep only exact pairs with cos >= T (the exact file may use a lower tau)
Always exits 1 on a malformed result (u >= v, or a pair reported twice).
Prints: exact, reported, matched, recall, precision, max_cos_diff, mean_abs_err.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

TOLERANCE = 1e-9


def files(arg):
    if os.path.isfile(arg):
        return [arg]
    found = sorted(glob.glob(arg + '.rank*.txt'))
    if not found:
        sys.exit(f'no file {arg} and no {arg}.rank*.txt')
    return found


def read_pairs(arg):
    """Sorted int64 keys (u << 32 | v) and their values."""
    parts = [pd.read_csv(f, sep=' ', header=None, usecols=[0, 1, 2], names=['u', 'v', 'c'],
                         dtype={'u': np.int64, 'v': np.int64, 'c': np.float64}) for f in files(arg)
             if os.path.getsize(f) > 0]
    if not parts:
        return np.zeros(0, np.int64), np.zeros(0)
    df = pd.concat(parts, ignore_index=True)
    if (df.u >= df.v).any():
        sys.exit(f'{arg}: a pair is not ordered u < v')
    keys = (df.u.values << 32) | df.v.values
    order = np.argsort(keys, kind='stable')
    keys, vals = keys[order], df.c.values[order]
    if len(keys) > 1 and (keys[1:] == keys[:-1]).any():
        sys.exit(f'{arg}: a pair is reported twice')
    return keys, vals


def main():
    args = sys.argv[1:]
    tau = None
    if '--tau' in args:
        i = args.index('--tau')
        tau = float(args[i + 1])
        del args[i:i + 2]
    mode = args[2] if len(args) > 2 else ''
    ek, ev = read_pairs(args[0])
    if tau is not None:
        keep = ev >= tau
        ek, ev = ek[keep], ev[keep]
    rk, rv = read_pairs(args[1])
    _, ei, ri = np.intersect1d(ek, rk, assume_unique=True, return_indices=True)
    diff = np.abs(ev[ei] - rv[ri])
    max_diff = diff.max() if len(diff) else 0.0
    mean_err = diff.mean() if len(diff) else 0.0
    matched = len(ei)
    recall = matched / len(ek) if len(ek) else 1.0
    precision = matched / len(rk) if len(rk) else 1.0
    print(f'exact {len(ek)} reported {len(rk)} matched {matched} recall {recall:.6f} '
          f'precision {precision:.6f} max_cos_diff {max_diff:.2e} mean_abs_err {mean_err:.2e}')
    ok = True
    if mode == '--equal':
        ok = max_diff <= TOLERANCE and matched == len(ek) == len(rk)
    elif mode == '--subset':
        ok = max_diff <= TOLERANCE and matched == len(rk)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
