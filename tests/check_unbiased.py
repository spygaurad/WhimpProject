#!/usr/bin/env python3
"""The sampling estimate count / rate is unbiased: check it over all true pairs.

Usage: python3 tests/check_unbiased.py EXACT PREFIX
  PREFIX is a whimp_wedge run with a tiny tau (every sampled pair is
  output); PREFIX.log holds its summary (s = the expected count at cosine 1).
  A true pair that was never sampled has estimate 0. count is about Poisson(rate * cos),
  so var(estimate) = cos / rate. The z-score of sum(estimate - cos) must be small.
"""
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from compare import read_pairs  # noqa: E402

ek, ev = read_pairs(sys.argv[1])
rk, rv = read_pairs(sys.argv[2])
log = dict(line.split(maxsplit=1) for line in open(sys.argv[2] + '.log') if len(line.split()) == 2)
rate = float(log['s'])         # E[count] = s cos
est = np.zeros(len(ek))
_, ei, ri = np.intersect1d(ek, rk, assume_unique=True, return_indices=True)
est[ei] = rv[ri]
z = (est - ev).sum() / math.sqrt((ev / rate).sum())
print(f'pairs {len(ek)} mean_estimate {est.mean():.6f} mean_cos {ev.mean():.6f} z {z:.3f}')
sys.exit(0 if abs(z) <= 4 else 1)
