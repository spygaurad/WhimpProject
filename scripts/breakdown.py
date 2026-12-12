#!/usr/bin/env python3
"""Where the time goes: one row per run, the run's time split into the categories of the
time-breakdown charts (scripts/plot_breakdown.py), plus accuracy and memory to annotate.

Each log line "<phase>_seconds" is the slowest rank's time for that phase; newer logs also have
"<phase>_seconds_mean", the mean over ranks. Phases run one after another on every rank.

  basis "mean" (newer logs): each category after the start-up (read, weights, distribute: the
      slowest rank, since rank 0 reads while the others wait) is the mean over ranks; the first collective after
      sampling (exchange, else select) starts only when the slowest sampler arrives, so
      sampling max - mean is taken out of it; "wait" = job time - the categories, so the bar
      adds up to the job's time.
  basis "max" (older logs): the slowest rank's path: read, setup, signatures, sampling at their
      max; what is left of the job's time after them is the select (at most its max) and the
      merge. No "wait" can be separated.
Older whimp_paper logs have no sketch_fetch_seconds: their signature time includes the fetch.

Categories: read (read + weights + distribute), sign, fetch (other ranks' signatures),
find (sampling), merge (exchange), combine / send_back (tree merge: rounds at the root, scatter),
select (select + row fetch + verify), output, wait.
Writes results/breakdown.csv. Usage: python3 scripts/breakdown.py [log pattern ...]
"""
import glob
import os
import re
import sys

import pandas as pd

PHASES = ['read', 'weights', 'distribute', 'signature', 'sketch_fetch', 'sampling', 'exchange',
          'merge_rounds', 'merge_scatter', 'select', 'fetch', 'verify', 'output']
CATS = ['read', 'sign', 'fetch_sigs', 'find', 'merge', 'combine', 'send_back', 'select', 'output', 'wait']


def fields(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            parts = line.split()
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def categories(f):
    """Split one run's time into CATS; returns (dict, basis)."""
    total = float(f['seconds'])
    mean = 'sampling_seconds_mean' in f
    get = lambda p: float(f.get(f'{p}_seconds_mean' if mean else f'{p}_seconds', 0))
    mx = lambda p: float(f.get(f'{p}_seconds', 0))
    c = dict.fromkeys(CATS, 0.0)
    if mean:
        v = {p: get(p) for p in PHASES}
        for p in ['read', 'weights', 'distribute']:   # rank 0 reads and sends; the others wait for it
            v[p] = mx(p)
        hold = 'exchange' if v['exchange'] > 0 else 'select'
        v[hold] -= min(v[hold], max(0.0, mx('sampling') - v['sampling']))
    else:
        v = {p: mx(p) for p in PHASES}
        used = sum(v[p] for p in ['read', 'weights', 'distribute', 'signature', 'sketch_fetch', 'sampling', 'output'])
        rest = max(0.0, total - used)                 # the slowest rank's time after sampling
        sel = min(rest, v['select'] + v['fetch'] + v['verify'])
        v['select'], v['fetch'], v['verify'] = sel, 0, 0
        v['exchange'] = rest - sel
    # the tree merge's exchange is its rounds of combining at the root plus sending back
    tree = v['merge_rounds'] + v['merge_scatter']
    if tree > 0:
        scale = min(1.0, v['exchange'] / tree)
        v['merge_rounds'] *= scale
        v['merge_scatter'] *= scale
        v['exchange'] -= v['merge_rounds'] + v['merge_scatter']
    c['read'] = v['read'] + v['weights'] + v['distribute']
    c['sign'] = v['signature']
    c['fetch_sigs'] = v['sketch_fetch']
    c['find'] = v['sampling']
    c['merge'] = v['exchange']
    c['combine'] = v['merge_rounds']
    c['send_back'] = v['merge_scatter']
    c['select'] = v['select'] + v['fetch'] + v['verify']
    c['output'] = v['output']
    c['wait'] = max(0.0, total - sum(c[k] for k in CATS if k != 'wait')) if mean else 0.0
    return c, 'mean' if mean else 'max'


rows = []
for pattern in sys.argv[1:] or ['results/runs/*.log', 'results/paper/*.log']:
    for log in sorted(glob.glob(pattern)):
        f = fields(log)
        if 'seconds' not in f or 'peak_mb_max_node' not in f:
            continue
        prefix = log[:-4]
        name = os.path.basename(prefix)
        m = re.match(r'(.+?)-n(\d+)-p(\d+)-.*-r(\d+)$', name)
        row = {'run': name, 'dataset': m.group(1), 'nodes': int(m.group(2)), 'ranks': int(m.group(3)),
               'rep': int(m.group(4)), 'program': f.get('program'), 'layout': f.get('layout'),
               'merge_kind': f.get('merge'), 'tau': float(f.get('tau', 'nan')), 's': float(f.get('s', 'nan')),
               'bits': float(f.get('bits', 0) or 0), 'sigma': float(f.get('sigma', 'nan')),
               'total': float(f['seconds']), 'peak_gb_node': float(f['peak_mb_max_node']) / 1024,
               'pairs': int(f.get('pairs', 0)), 'samples': float(f.get('samples', 0)),
               'sampling_max': float(f.get('sampling_seconds', 0)),
               'sampling_mean': float(f.get('sampling_seconds_mean', 'nan')),
               'combined_signatures': 'sketch_fetch_seconds' not in f and f.get('program') == 'whimp_paper'}
        cats, row['basis'] = categories(f)
        row.update(cats)
        if os.path.exists(prefix + '.recall'):            # "exact X reported Y matched Z recall R precision P ..."
            w = open(prefix + '.recall').read().split()
            kv = {w[i]: w[i + 1] for i in range(0, len(w) - 1, 2)}
            row['recall'], row['precision'] = float(kv.get('recall', 'nan')), float(kv.get('precision', 'nan'))
        e = fields(prefix + '.eval')                          # the paper's per-vertex score
        if e:
            row['score'] = float(e['all_mean_min'])
            row['frac_ge_08'] = float(e['all_frac_min_ge_0.8'])
            row['sample_precision'], row['sample_recall'] = float(e['sample_precision']), float(e['sample_recall'])
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv('results/breakdown.csv', index=False)
print(f'wrote results/breakdown.csv: {len(df)} runs')
if len(df):
    pd.set_option('display.width', 250)
    print(df[['dataset', 'nodes', 'program', 'layout', 'merge_kind', 's', 'bits', 'rep', 'basis'] + CATS + ['total']]
          .round(2).to_string(index=False))
