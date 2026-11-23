#!/usr/bin/env python3
"""Per-world held-out path counts for L4 sections 1-9 (L4_amendment1, amendment 4 as kept by amendment 7), from
oracle caches only, before any L4 network is scored.

Rule: 10,000 paths per network (amendment 1); a world that is not scorable for an outcome is counted again at
20,000, 30,000, ... up to 100,000 (amendment 4), and is scored at the smallest count at which that outcome is
scorable (amendment 7: per outcome). Stream: bridge.paths(world, 100, 200, (HELDOUT_STREAM,), start=lo),
World.observe(batch = chunk index), chunk 100, quota 3,000, so the first n paths of a larger set are the n-path
set (prefix check: --prefix-check).

Input: DIR/n<N>/cache_<tag>.json (retention_l4.py cache --pilot-paths N --chunk 100 --bin-quota 3000).
Outcomes per scored set (the sets of stage_cache: last_room on both oracle lags in timed worlds, derived_m4 on
the secondary lag otherwise):
  single    rho at lag 4 and drho4: lag-4 bin >= MIN_SPLIT balanced states
  half      half-life and A4: >= SCORE_BINS_MIN bins inside lags 1..32 with >= MIN_SPLIT each
  payoff    timed worlds: the bin holding the payoff lag L has >= MIN_SPLIT balanced states
structural: the set has no eligible state at all (no alias group with two classes), or an outcome's bins hold no
eligible state at the first count (the lag-4 bin; fewer than SCORE_BINS_MIN bins in 1..32 with any eligible state;
the payoff bin, which is empty where the payoff step is not silent); no count can change it.
Writes DIR/count_table.csv and DIR/count_table.json (with the sha256 of the CSV and of every cache file read),
and prints the worlds and outcomes that still need a larger count.

    python project7_retention/analysis/l4_count_table.py --dir <counts dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LEVELS = tuple(range(10_000, 100_001, 10_000))


def payoff_lag(tag):
    from project7_retention.analysis import retention_l4 as L
    if tag.startswith('l4_value_zero_L'):
        return int(tag.rsplit('L', 1)[1])
    return L.CUE_L.get(tag, 8 if tag in L.SWEEPS['payoff_views'] else None)


def outcomes(set_doc, tag):
    from project7_retention.analysis import retention_l4 as L
    c = set_doc['counts']
    elig = sum(b['eligible'] for b in c['bins'])
    lw = payoff_lag(tag) if set_doc['clock'] != 'secondary' else None
    pb = next((b for b in c['bins'] if lw is not None and b['lo'] <= lw <= b['hi']), None)
    pay = pb['balanced'] if pb else None
    l4 = next(b for b in c['bins'] if b['lo'] == L.LAG4 and b['hi'] == L.LAG4)
    inr = [b for b in c['bins'] if b['lo'] >= L.SCORE_RANGE[0] and b['hi'] <= L.SCORE_RANGE[1]]
    # an outcome whose bins hold no eligible state cannot be filled by more paths: structural
    structural = dict(single=l4['eligible'] == 0, half=sum(b['eligible'] > 0 for b in inr) < L.SCORE_BINS_MIN,
                      payoff=(pb is None or pb['eligible'] == 0) if lw is not None else None)
    return dict(eligible=elig, lag4_balanced=c['lag4_balanced'], n_qualifying=c['n_qualifying'], payoff_lag=lw,
                payoff_balanced=pay, single=c['lag4_balanced'] >= L.MIN_SPLIT, half=c['n_qualifying'] >= L.SCORE_BINS_MIN,
                payoff=(pay is not None and pay >= L.MIN_SPLIT) if lw is not None else None, structural=structural)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--name', default='count_table', help='output stem (a working survey before the final table)')
    a = ap.parse_args(argv)
    d = Path(a.dir)
    tags = list(json.loads((Path(__file__).resolve().parents[1] / 'predictions' / 'L4.json').read_text())['entries'])
    rows, read = [], {}
    for tag in tags:
        by_level = {}
        for n in LEVELS:
            f = d / f'n{n}' / f'cache_{tag}.json'
            if f.exists():
                doc = json.loads(f.read_text())
                assert doc['n_paths'] == n and doc['chunk'] == 100 and doc['quota'] == 3000, f
                by_level[n] = doc
                read[str(f)] = sha(f)
        if not by_level:
            rows.append(dict(world=tag, set=None, status='no cache'))
            continue
        for k in by_level[min(by_level)]['sets']:
            first = outcomes(by_level[min(by_level)]['sets'][k], tag)
            row = dict(world=tag, set=k, clock=by_level[min(by_level)]['sets'][k]['clock'], payoff_lag=first['payoff_lag'],
                       levels_counted=sorted(by_level))
            if first['eligible'] == 0:
                row |= dict(status='structural: no eligible state', n_single=None, n_half=None, n_payoff=None)
                rows.append(row)
                continue
            row['status'] = 'counted'
            for o in ('single', 'half', 'payoff'):
                ok = [n for n in sorted(by_level) if outcomes(by_level[n]['sets'][k], tag)[o]]
                if first[o] is None:
                    row[f'n_{o}'] = None
                elif ok:
                    row[f'n_{o}'] = ok[0]
                elif first['structural'][o]:
                    row[f'n_{o}'] = 'structural: no eligible state in its bins'
                else:
                    row[f'n_{o}'] = f'not scorable up to {max(by_level)}'
            last = outcomes(by_level[max(by_level)]['sets'][k], tag)
            row |= dict(lag4_balanced_at_max=last['lag4_balanced'], n_qualifying_at_max=last['n_qualifying'],
                        payoff_balanced_at_max=last['payoff_balanced'])
            rows.append(row)
    t = pd.DataFrame(rows)
    csv = d / f'{a.name}.csv'
    if csv.exists():
        raise FileExistsError(csv)
    t.to_csv(csv, index=False)
    need = t[t.apply(lambda r: any(isinstance(r.get(f'n_{o}'), str) and r[f'n_{o}'].startswith('not scorable')
                                   for o in ('single', 'half', 'payoff')), axis=1)]
    doc = dict(rule='L4_amendment1 (10,000) with L4_amendment4 escalation in steps of 10,000 to 100,000, per outcome (L4_amendment7)',
               stream='bridge.paths start=lo, World.observe batch = chunk index, chunk 100, quota 3,000, HELDOUT_STREAM',
               count_table_csv_sha256=sha(csv), caches_read=read, n_rows=len(t),
               still_needing_more_paths=need[['world', 'set']].to_dict('records'))
    with open(d / f'{a.name}.json', 'x') as f:
        json.dump(doc, f, indent=1)
    pd.set_option('display.width', 250)
    print(t.drop(columns=['levels_counted']).to_string(index=False))
    print('csv sha256', doc['count_table_csv_sha256'])
    print('still needing more paths:', doc['still_needing_more_paths'])


if __name__ == '__main__':
    main()
