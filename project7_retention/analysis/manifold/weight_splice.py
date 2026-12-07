"""Ledger section 86, W1 follow-up (exploratory): which weights carry the fast stop at a new wall.
Run in robust_20261124/EM/ED: python weight_splice.py OUTDIR W_CROSS_RUNS W_OWN_RUNS LANE NLANES [STEP] [rank]
rank: instead of block swaps, P plus the top-k singular components of the recurrent-weight change.
Reuses the worlds, anchors and blind-rollout measure of wall_change.py (its code above 'S = []' is executed unchanged).
For each network: P = step 0 (the parent), C = STEP (default 245, after the stop has changed in W1).
Variants: P, C, P with one block taken from C ('P+blk'), and C with one block put back from P ('C-blk').
Blocks: view (input weights of the 147 view inputs), act (input weights of the 5 action inputs), rec (recurrent weights),
gain (bias and layer-norm scale). The output weights do not enter blind rollouts or the place decoder.
disp_own decodes with the variant's own wake templates (the W1 measure); disp_par decodes with the parent's templates.
Peak: as wall_change.py, 600 paths x 200 x 500 x 4 B = 240 MB states per world, x3 working copies."""
import sys
_src = open(__file__.replace('weight_splice.py', 'wall_change.py')).read().split('\nS = []\n')[0]
exec(compile(_src, 'wall_change.py', 'exec'))
from project7_retention.training import train as T_

STEP = int(sys.argv[6]) if len(sys.argv) > 6 else 245
RANK = len(sys.argv) > 7 and sys.argv[7] == 'rank'
BLOCKS = dict(view=('rnn.cell.weight_ih', slice(0, 147)), act=('rnn.cell.weight_ih', slice(147, 152)),
              rec=('rnn.cell.weight_hh', slice(None)), gain=(('rnn.cell.bias', 'rnn.cell.scale'), slice(None)))


def sd_of(rd, step): return torch.load(rd / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)['model']


def mix(base, donor, blk):
    s = {k: v.clone() for k, v in base.items()}; keys, sl = BLOCKS[blk]
    for k in (keys if isinstance(keys, tuple) else (keys,)):
        if s[k].dim() == 2: s[k][:, sl] = donor[k][:, sl]
        else: s[k] = donor[k].clone()
        alias = {'rnn.cell.weight_ih': 'W_in', 'rnn.cell.weight_hh': 'W', 'rnn.cell.bias': 'bias'}.get(k)
        if alias: s[alias] = s[k]
    return s


def blind(core, q, dc):
    out = {}
    for md, An in q['anch'].items():
        p, t, tg, pp, n_, k = map(np.array, zip(*An)); h = H3[p, t]
        seq = [oh(1, tg)] * 4 if md == 'face' else [oh(0, pp), oh(1, tg)] + [oh(1, tg)] * 4
        for ac in seq:
            with torch.no_grad(): h, _ = core.rnn.cell(torch.cat([torch.zeros(len(p), 147), ac], 1), torch.zeros(len(p), 500), (h, 0))
        ds = ((q['xy'][dc(h.numpy())] - q['xy'][q['cell'][p, t]]) * dv[tg]).sum(1)
        for kk in ('barrier', 'outer', 'free'): out[(md, kk)] = (int((k == kk).sum()), float(ds[k == kk].mean()))
    return out


NETS = []
for arm, root in (('cross', sys.argv[2]), ('own', sys.argv[3])):
    for cf in sorted(glob.glob(root + '/*/seed_*/config.json')): NETS.append((arm, json.loads(Path(cf).read_text()), Path(cf).parent))
lane, nl = int(sys.argv[4]), int(sys.argv[5]); R, Wd = [], []
for arm, cfg, rd in NETS[lane::nl]:
    test, seed = cfg['world'], cfg['seed']; q = W[test]; P, Cw = sd_of(rd, 0), sd_of(rd, STEP)
    for blk, (keys, sl) in BLOCKS.items():
        for k in (keys if isinstance(keys, tuple) else (keys,)):
            a, b = P[k][:, sl] if P[k].dim() == 2 else P[k], Cw[k][:, sl] if Cw[k].dim() == 2 else Cw[k]
            Wd.append(dict(arm=arm, world=test, seed=seed, step=STEP, block=blk, param=k, rel_change=float((b - a).norm() / a.norm()), abs_change=float((b - a).norm())))
    variants = [('P', P), ('C', Cw)] + [(f'P+{b}', mix(P, Cw, b)) for b in BLOCKS] + [(f'C-{b}', mix(Cw, P, b)) for b in BLOCKS]
    if RANK:     # P plus the top-k singular components of the recurrent change C - P
        U, S_, V = torch.linalg.svd(Cw['rnn.cell.weight_hh'] - P['rnn.cell.weight_hh']); variants = variants[:2]
        Wd.append(dict(arm=arm, world=test, seed=seed, step=STEP, block='rec_sv', param=','.join(f'{v:.4f}' for v in S_[:16].tolist())))
        for kr in (1, 2, 4, 8, 16, 64):
            s = {k: v.clone() for k, v in P.items()}; s['rnn.cell.weight_hh'] = s['W'] = P['rnn.cell.weight_hh'] + (U[:, :kr] * S_[:kr]) @ V[:kr]; variants.append((f'P+rec_r{kr}', s))
    dcP = None
    for name, sd in variants:
        core = T_.build_net(147, 5, 5, 500, 0).core; core.load_state_dict(sd, strict=False); core.eval()
        H3 = run(core, q); Pa, Pb, dc, acc, err = codes(q, H3); dcP = dc if dcP is None else dcP
        o = blind(core, q, dc); op = blind(core, q, dcP)
        for (md, kk), (n, d) in o.items(): R.append(dict(arm=arm, world=test, seed=seed, step=STEP, variant=name, acc=acc, err=err, anchor=md, kind=kk, n=n, disp_own=d, disp_par=op[(md, kk)][1]))
        del core, H3
    print(arm, test, seed, flush=True)
    pd.DataFrame(R).to_csv(OUT / f'splice_{"rank_" * RANK}{STEP}_{lane}.csv', index=False); pd.DataFrame(Wd).to_csv(OUT / f'splice_dw_{"rank_" * RANK}{STEP}_{lane}.csv', index=False)
