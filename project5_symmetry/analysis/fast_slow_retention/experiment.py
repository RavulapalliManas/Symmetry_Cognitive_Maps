"""Training and sealed evaluation for the fast–slow memory comparison.

All entry points are explicit. With 32 pairs, 96 steps and 128 hidden units
the state stack is about 3.15 MB in float32 before autograd. Evaluation holds
only short probe summaries, one model, and at most one batch on the device.
"""
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import interventions, matching
from .model import ARMS, WIDTH, Predictor
from .task import ANCHOR, SCENES, LAGS, TwinRooms, digest

MODULES = ("model.py", "task.py", "matching.py", "interventions.py", "experiment.py")
BANKS = {"probe_fit": 83, "goal_fit": 97, "goal_cal": 109, "assessment": 127}
PHASE_KEY = {"development": 163200017, "confirmation": 163500019}
DEFAULT_DEV = (16311, 16312, 16313, 16314)
DEFAULT_REPEATS = 16


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data, *, exclusive=False):
    if exclusive and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    partial = path.with_suffix(path.suffix+".partial")
    partial.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    partial.replace(path)


def file_hash(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def code_hash():
    folder = Path(__file__).parent
    digest = {name:file_hash(folder/name) for name in MODULES}
    digest["utils/thetaRNN.py"] = file_hash(folder.parents[2]/"utils"/"thetaRNN.py")
    return digest


def torch_inputs(batch, device):
    pairs,rooms,time,dim = batch.x.shape
    return torch.from_numpy(batch.x.reshape(pairs*rooms,time,dim)).to(device)


def checkpoint(out, phase, arm, seed):
    return out/phase/arm/f"{seed}.pt"


def require_lock(out, rooms):
    lock = read_json(out/"locked_design.json")
    if lock["code"] != code_hash() or lock["world"] != rooms.spec_hash:
        raise ValueError("the source or world changed after the comparison was frozen")
    if lock["development_hash"] != file_hash(out/"development"/"retention.json"):
        raise ValueError("development metrics changed after the comparison was frozen")
    return lock


def train_one(out, phase, arm, seed, settings, rooms, device):
    path = checkpoint(out,phase,arm,seed)
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = Predictor(ARMS[arm]).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=settings["lr"])
    start = 0
    tape = "start"
    if path.exists():
        previous = torch.load(path,weights_only=True,map_location="cpu")
        validate_snapshot(previous,rooms,phase,arm,seed,settings)
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        start,tape = previous["update"],previous["tape"]
    if start == settings["steps"]:
        return
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = monotonic()
    for step in range(start,settings["steps"]):
        # Keys depend on phase, seed and step, so interruptions and model order
        # cannot change the experience within a paired comparison.
        rng = np.random.default_rng([PHASE_KEY[phase],seed,step,61])
        cells = rng.integers(len(rooms.xy),size=settings["batch_pairs"])
        batch = rooms.batch(rng,cells,"train")
        x = torch_inputs(batch,device)
        y = torch.from_numpy(batch.target.reshape(x.shape[0],x.shape[1],-1)).to(device)
        mask = torch.from_numpy(batch.valid.repeat(2,axis=0)).to(device)
        optimizer.zero_grad(set_to_none=True)
        error = (model(x)-y).square().mean(-1)
        loss = error[mask].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if device.type=="cuda" and torch.cuda.max_memory_allocated(device)>settings["gpu_memory_mib"]*2**20:
            raise RuntimeError("measured allocation exceeds the frozen GPU memory allowance")
        token = digest(batch.trajectory,batch.cell)
        tape = sha256((tape+token).encode()).hexdigest()
        if (step+1)%settings["save_every"]==0 or step==settings["steps"]-1:
            temp = path.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                update=step+1, settings=settings, phase=phase, arm=arm, arm_spec=asdict(ARMS[arm]),
                seed=seed, world=rooms.spec_hash, tape=tape, code=code_hash(),
                loss=float(loss.detach().cpu()), seconds_this_session=monotonic()-begin,
                parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
                gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0),
                temp)
            temp.replace(path)


def validate_snapshot(rec, rooms, phase, arm, seed, settings):
    if (rec["phase"],rec["arm"],rec["seed"],rec["world"]) != (phase,arm,seed,rooms.spec_hash):
        raise ValueError("checkpoint identity differs from the requested run")
    if rec["arm_spec"] != asdict(ARMS[arm]) or rec["settings"] != settings or rec["code"] != code_hash():
        raise ValueError("checkpoint configuration or source differs")


def load_model(out, phase, arm, seed, settings, rooms, device):
    path = checkpoint(out,phase,arm,seed)
    rec = torch.load(path,weights_only=True,map_location="cpu")
    validate_snapshot(rec,rooms,phase,arm,seed,settings)
    if rec["update"] != settings["steps"]:
        raise ValueError(f"training has not reached the frozen checkpoint: {path}")
    model = Predictor(ARMS[arm]).to(device)
    model.load_state_dict(rec["model"])
    return model.eval(),file_hash(path),rec["tape"]


def batches(rooms, phase, bank, repeats, control="intact"):
    rng = np.random.default_rng([PHASE_KEY[phase],BANKS[bank],932])
    cells = rng.permutation(np.repeat(np.arange(len(rooms.xy)),repeats))
    for offset in range(0,len(cells),32):
        yield rooms.batch(rng,cells[offset:offset+32],phase,control=control)


def bank_features(model, rooms, phase, bank, repeats, device, *, control="intact",
                  read_context=True, sides=(0,1)):
    traces, all_contrast, keys = [], [], []
    means = np.zeros((len(rooms.xy),len(sides),WIDTH))
    count = np.zeros(len(rooms.xy),dtype=int)
    square = 0.
    denominator = 0
    with torch.inference_mode():
        for paired in batches(rooms,phase,bank,repeats,control):
            # Source fitting and held-out source checks never forward room B.
            z = paired.x[:,sides]
            x = torch.from_numpy(z.reshape(-1,*z.shape[2:])).to(device)
            h = model.states(x).reshape(len(z),len(sides),z.shape[2],-1)
            current = h[:,:,ANCHOR].cpu().numpy()
            np.add.at(means,paired.cell,current)
            np.add.at(count,paired.cell,1)
            keys.append(digest(paired.trajectory,paired.cell))
            if read_context:
                if sides!=(0,1):
                    raise ValueError("context assays require real twin histories")
                traces.append(h[:,:,LAGS,:].cpu().numpy())
                take = torch.as_tensor(paired.query,device=device)
                p = model.head(h[torch.arange(len(z),device=device),:,take]).cpu().numpy()
                truth = paired.target[np.arange(len(z)),:,paired.query]
                all_contrast.extend(matching.forecast_contrast(p,truth))
                actual = torch.from_numpy(paired.target).to(device)
                error = (model.head(h)-actual).square().mean(-1).cpu().numpy()
                square += (error*paired.valid[:,None,:]).sum(dtype=np.float64)
                denominator += 2*int(paired.valid.sum())
                if control=="ambiguous":
                    np.testing.assert_allclose(p[:,0],p[:,1],atol=1e-6,rtol=0)
    if not np.all(count==repeats):
        raise ValueError("missing or duplicate position coverage")
    return dict(means=means/count[:,None,None], hash=sha256("".join(keys).encode()).hexdigest(),
                h=np.concatenate(traces) if read_context else None,
                reveal=float(np.mean(all_contrast)) if read_context else None,
                view=float(square/denominator) if read_context else None)


def assess_one(model, rooms, phase, repeats, device):
    fit,a,b,c = [bank_features(model,rooms,phase,bank,repeats,device,control=control)
                 for bank,control in (("probe_fit","intact"),("assessment","intact"),
                                      ("assessment","ambiguous"),("assessment","swapped"))]
    if len({a["hash"],b["hash"],c["hash"]})!=1 or fit["hash"]==a["hash"]:
        raise ValueError("probe controls or fit/held-out paths violate the tape contract")
    np.testing.assert_allclose(b["reveal"],0.,atol=1e-6,rtol=0)
    np.testing.assert_allclose(c["reveal"],-a["reveal"],atol=1e-5,rtol=0)
    return dict(**matching.retention(fit["h"],a["h"],b["h"],c["h"]),
                reveal_contrast=a["reveal"], view_mse=a["view"],
                probe_fit_hash=fit["hash"],assessment_hash=a["hash"])


def selection(args,rooms):
    """Development may run a subset to test feasibility. Freezing requires a complete grid."""
    if args.phase=="development":
        arms = args.arms or list(ARMS)
        seeds = args.seeds or DEFAULT_DEV
        settings=dict(steps=args.steps,batch_pairs=args.batch_pairs,lr=args.lr,save_every=args.save_every,
                      gpu_memory_mib=args.gpu_memory_mib,repeats=args.repeats)
    else:
        frozen = require_lock(args.out,rooms)
        arms,seeds,settings = frozen["arms"],frozen["confirmation_seeds"],frozen["settings"]
        if args.arms or args.seeds:
            raise ValueError("confirmation uses the locked arm and seed lists")
    if not (1 <= settings["batch_pairs"] <= 32 and 1 <= settings["repeats"] <= 24):
        raise ValueError("batch and evaluation counts must fit the declared memory limits")
    if len(set(seeds))!=len(seeds) or len(set(arms))!=len(arms):
        raise ValueError("arm and seed lists must be unique")
    if any(settings[k]<=0 for k in ("steps","save_every","gpu_memory_mib","lr")):
        raise ValueError("training settings must be positive")
    return arms,list(seeds),settings


def assess(args, rooms, device, arms, seeds, settings):
    path = args.out/args.phase/"retention.json"
    if path.exists():
        raise FileExistsError(path)
    scores,tapes = {},{}
    for arm,seed in product(arms,seeds):
        model,tag,tape = load_model(args.out,args.phase,arm,seed,settings,rooms,device)
        record = assess_one(model,rooms,args.phase,settings["repeats"],device)
        witness = (tape,record["probe_fit_hash"],record["assessment_hash"])
        if tapes.setdefault(seed,witness)!=witness:
            raise ValueError("paired arms did not use the same tapes")
        scores.setdefault(arm,{})[str(seed)] = dict(**record,checkpoint=tag)
        del model
    save_json(path,dict(scores=scores,world=rooms.spec_hash,code=code_hash(),
                        settings=settings,seeds=seeds),exclusive=True)


def freeze(args,rooms):
    dev = read_json(args.out/"development"/"retention.json")
    if dev["world"]!=rooms.spec_hash or dev["code"]!=code_hash():
        raise ValueError("development report does not describe this implementation")
    if set(dev["scores"])!=set(ARMS) or len(dev["seeds"])<2:
        raise ValueError("freezing requires the full development grid and independent lineages")
    seeds = args.confirm_seeds
    if len(seeds)<2 or len(seeds)!=len(set(seeds)) or set(seeds)&set(dev["seeds"]):
        raise ValueError("confirmation requires independent lineages disjoint from development")
    margins = np.array([args.retention_margin]*len(LAGS)+[args.reveal_margin,args.view_margin])
    if np.any(margins<=0) or not np.isfinite(margins).all():
        raise ValueError("equivalence margins must be positive and finite")
    means = {arm:np.mean([matching.acquisition_vector(r) for r in s.values()],axis=0)
             for arm,s in dev["scores"].items()}
    from_split = [a for a in ARMS if a.startswith("split_")]
    # Select by the native context-dependent forecast, then longer-lag retention,
    # then overall view error. Target states and goal scores are unavailable here.
    candidate = min(from_split,key=lambda arm:(-means[arm][-2],-means[arm][len(LAGS)-1],means[arm][-1],arm))
    options = {}
    for family in ("uniform","heterogeneous"):
        available = [a for a in ARMS if a.startswith(family+"_")]
        options[family] = min(available,key=lambda a: (np.max(np.abs(means[a]-means[candidate])/margins),a))
    for limit in (args.target_advantage,args.target_noninferiority,args.min_retention,args.min_reveal):
        if not np.isfinite(limit) or limit<=0:
            raise ValueError("practical margins and minimum effects must be finite and positive")
    if not .5 < args.min_retention <= 1.:
        raise ValueError("minimum late retention must exceed chance")
    primary = ["current",*options.values(),candidate]
    feedback = candidate.replace("split_","feedback_",1)
    chosen = [*primary,feedback]
    save_json(args.out/"locked_design.json",dict(world=rooms.spec_hash,code=code_hash(),
        development_hash=file_hash(args.out/"development"/"retention.json"),settings=dev["settings"],
        arms=chosen,primary_arms=primary,feedback=feedback,candidate=candidate,
        controls=options,confirmation_seeds=seeds,
        margins=margins.tolist(),source_maximum=.75,source_gap=.08,
        min_retention=args.min_retention,min_reveal=args.min_reveal,
        target_advantage=args.target_advantage,target_noninferiority=args.target_noninferiority),
        exclusive=True)


def source_only(out, rooms, lock, metrics, device):
    g = matching.goal_design(rooms.xy,PHASE_KEY["confirmation"]+521)
    fits_by_seed, gates, feedback_gates, identities = {},{},{},{}
    repeats = lock["settings"]["repeats"]
    for seed in lock["confirmation_seeds"]:
        fits = {}
        for arm in lock["arms"]:
            model,tag,_ = load_model(out,"confirmation",arm,seed,lock["settings"],rooms,device)
            observed = metrics["scores"][arm][str(seed)]
            if tag!=observed["checkpoint"]:
                raise ValueError("checkpoint changed after retention scoring")
            A,B,D = [bank_features(model,rooms,"confirmation",bank,repeats,device,
                                   read_context=False,sides=(0,))
                     for bank in ("goal_fit","goal_cal","assessment")]
            if len({A["hash"],B["hash"],D["hash"],observed["probe_fit_hash"]})!=4:
                raise ValueError("goal and probe banks are not independent")
            if D["hash"]!=observed["assessment_hash"]:
                raise ValueError("held-out source paths differ from the retention assay")
            fits[arm] = matching.source_fit(A["means"][:,0],B["means"][:,0],D["means"][:,0],g)
            identities[f"{arm}/{seed}"] = tag
            del model
        fits_by_seed[seed] = fits
        primary = {arm:fits[arm] for arm in lock["primary_arms"]}
        feedback = {arm:fits[arm] for arm in (lock["candidate"],lock["feedback"])}
        limits = (lock["source_maximum"],lock["source_gap"])
        gates[str(seed)] = matching.source_match(primary,*limits)
        feedback_gates[str(seed)] = matching.source_match(feedback,*limits)
    return g,fits_by_seed,gates,feedback_gates,identities


def match(args,rooms,device):
    out = args.out
    lock = require_lock(out,rooms)
    metrics = read_json(out/"confirmation"/"retention.json")
    if (metrics["world"]!=rooms.spec_hash or metrics["code"]!=code_hash()
        or metrics["settings"]!=lock["settings"] or set(metrics["scores"])!=set(lock["arms"])
        or metrics["seeds"]!=lock["confirmation_seeds"]):
        raise ValueError("held-out retention report differs from the locked design")
    a = metrics["scores"][lock["candidate"]]
    equiv = {}
    for family,arm in lock["controls"].items():
        b = metrics["scores"][arm]
        diff = [matching.acquisition_vector(a[str(seed)])-matching.acquisition_vector(b[str(seed)])
                for seed in lock["confirmation_seeds"]]
        equiv[family] = matching.equivalence(diff,lock["margins"])
    actual = np.asarray([[a[str(seed)]["retention"][-1],a[str(seed)]["reveal_contrast"]]
                         for seed in lock["confirmation_seeds"]])
    lower = matching.intervals(actual)[0]
    retains_context = bool(np.all(lower >= [lock["min_retention"],lock["min_reveal"]]))
    _,_,source,feedback_source,identities = source_only(out,rooms,lock,metrics,device)
    save_json(out/"confirmation"/"match.json",dict(
        retention=equiv,source=source,feedback_source=feedback_source,checkpoints=identities,
        retains_context=retains_context,retention_and_reveal_lower=lower.tolist(),
        metric_labels=[*(f"retention_lag_{n}" for n in LAGS),"reveal_contrast","view_mse"],
        retention_hash=file_hash(out/"confirmation"/"retention.json"),
        lock_hash=file_hash(out/"locked_design.json"),
        passed=bool(retains_context and all(k["passed"] for k in equiv.values())
                    and all(k["passed"] for k in source.values()))),
        exclusive=True)


def protected_reports(out,rooms):
    lock = require_lock(out,rooms)
    sealed = read_json(out/"confirmation"/"match.json")
    retention_path = out/"confirmation"/"retention.json"
    if sealed["lock_hash"]!=file_hash(out/"locked_design.json") or sealed["retention_hash"]!=file_hash(retention_path):
        raise ValueError("design or retention report changed after matching")
    if not sealed["passed"]:
        raise ValueError("retention/source matching failed; target scores stay sealed")
    return lock,sealed,read_json(retention_path)


def transfer(args,rooms,device):
    out = args.out
    lock,sealed,metrics = protected_reports(out,rooms)
    g, fits_by_seed,_,_,identities = source_only(out,rooms,lock,metrics,device)
    if identities!=sealed["checkpoints"]:
        raise ValueError("checkpoints changed after source matching")
    records, feedback_records = {},{}
    feedback_passed = all(r["passed"] for r in sealed["feedback_source"].values())
    score_arms = lock["arms"] if feedback_passed else lock["primary_arms"]
    for arm,seed in product(score_arms,lock["confirmation_seeds"]):
        model,tag,_ = load_model(out,"confirmation",arm,seed,lock["settings"],rooms,device)
        if tag!=identities[f"{arm}/{seed}"]:
            raise ValueError("checkpoint changed before target scoring")
        target = bank_features(model,rooms,"confirmation","assessment",lock["settings"]["repeats"],device,
                               read_context=False,sides=(1,))
        if target["hash"]!=metrics["scores"][arm][str(seed)]["assessment_hash"]:
            raise ValueError("target paths differ from the paired retention assay")
        for bank,values in (("source",records),("feedback_source",feedback_records)):
            gains = sealed[bank][str(seed)]["gained"]
            if arm not in gains or (bank=="feedback_source" and not feedback_passed):
                continue
            raw = matching.target_score(target["means"][:,0],fits_by_seed[seed][arm],gains[arm],g)
            values.setdefault(arm,{})[str(seed)] = dict(nmse=float(raw[:,0].mean()),
                shape=float(raw[:,1].mean()),fold_nmses=raw[:,0].tolist(),fold_shapes=raw[:,1].tolist())
        del model
    candidate = records[lock["candidate"]]
    keys = [str(s) for s in lock["confirmation_seeds"]]
    contrasts = {name:[candidate[k]["nmse"]-records[arm][k]["nmse"] for k in keys]
                 for name,arm in {"current":"current",**lock["controls"]}.items()}
    limits = matching.intervals(np.asarray(list(contrasts.values())).T)
    checks = {name:dict(deltas=d,limits=limits[:,i].tolist())
              for i,(name,d) in enumerate(contrasts.items())}
    passed = limits[1,0] <= lock["target_noninferiority"] and np.all(limits[1,1:]<=-lock["target_advantage"])
    save_json(out/"confirmation"/"transfer.json",dict(scores=records,contrasts=checks,
                 feedback_scores=feedback_records,feedback_source_passed=feedback_passed,
                 passed_practical_gate=bool(passed)),exclusive=True)


def intervene(args,rooms,device):
    out = args.out
    lock,sealed,metrics = protected_reports(out,rooms)
    if not (out/"confirmation"/"transfer.json").is_file():
        raise ValueError("complete the protected transfer comparison first")
    g, fits_by_seed,_,_,identities = source_only(out,rooms,lock,metrics,device)
    if identities!=sealed["checkpoints"]:
        raise ValueError("checkpoints changed after source matching")
    repeats = lock["settings"]["repeats"]
    report = out/"confirmation"/"interventions"
    feedback_passed = all(r["passed"] for r in sealed["feedback_source"].values())
    comparisons = [("source",arm) for arm in lock["primary_arms"]]
    if feedback_passed:
        comparisons += [("feedback_source",arm) for arm in (lock["candidate"],lock["feedback"])]
    with torch.inference_mode():
        for (bank,arm),seed in product(comparisons,lock["confirmation_seeds"]):
            path = report/bank/f"{arm}_{seed}.json"
            if path.exists():
                retained = read_json(path)
                if retained["checkpoint"] != identities[f"{arm}/{seed}"]:
                    raise ValueError("cached intervention belongs to a different checkpoint")
                continue
            model,tag,_ = load_model(out,"confirmation",arm,seed,lock["settings"],rooms,device)
            if tag != identities[f"{arm}/{seed}"]:
                raise ValueError("checkpoint changed before the intervention")
            direction = interventions.source_axis(
                model,batches(rooms,"confirmation","probe_fit",repeats),device)
            rows = interventions.evaluate(
                model,batches(rooms,"confirmation","assessment",repeats),
                batches(rooms,"confirmation","goal_fit",repeats),
                direction,fits_by_seed[seed][arm],sealed[bank][str(seed)]["gained"][arm],g,device,seed)
            save_json(path,dict(arm=arm,seed=seed,checkpoint=tag,rows=rows),exclusive=True)
            del model


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    sub = p.add_subparsers(dest="command",required=True)
    sub.add_parser("check")
    for command in ("train","assess"):
        s = sub.add_parser(command)
        s.add_argument("--phase",choices=PHASE_KEY,required=True)
        s.add_argument("--arms",choices=ARMS,nargs="+")
        s.add_argument("--seeds",type=int,nargs="+")
        s.add_argument("--steps",type=int,default=1200)
        s.add_argument("--batch-pairs",type=int,default=24)
        s.add_argument("--lr",type=float,default=.002)
        s.add_argument("--save-every",type=int,default=100)
        s.add_argument("--gpu-memory-mib",type=int,default=2048)
        s.add_argument("--repeats",type=int,default=DEFAULT_REPEATS)
    s = sub.add_parser("freeze")
    s.add_argument("--confirm-seeds",type=int,nargs="+",required=True)
    s.add_argument("--retention-margin",type=float,default=.05)
    s.add_argument("--reveal-margin",type=float,required=True)
    s.add_argument("--view-margin",type=float,required=True)
    s.add_argument("--min-retention",type=float,default=.55)
    s.add_argument("--min-reveal",type=float,default=.05)
    s.add_argument("--target-advantage",type=float,default=.05)
    s.add_argument("--target-noninferiority",type=float,default=.02)
    sub.add_parser("match")
    sub.add_parser("transfer")
    sub.add_parser("intervene")
    return p


def main():
    args = parser().parse_args()
    rooms = TwinRooms()
    if args.command=="check":
        fixtures = matching.known_answers()
        renderer = {}
        cells = np.arange(len(rooms.xy))
        for scene in SCENES:
            delays = []
            pairs = 0
            for bank,group in enumerate(np.array_split(cells,2)):
                intact,ambiguous,swapped = [
                    rooms.batch(np.random.default_rng([11,bank]),group,scene,control=control)
                    for control in ("intact","ambiguous","swapped")
                ]
                for control in (ambiguous,swapped):
                    np.testing.assert_array_equal(control.trajectory,intact.trajectory)
                    np.testing.assert_array_equal(control.target,intact.target)
                    np.testing.assert_array_equal(control.x[:,:,1:],intact.x[:,:,1:])
                np.testing.assert_array_equal(swapped.x[:,:,0],intact.x[:,::-1,0])
                # A reveal after the final probe is needed to test anticipation.
                if np.min(intact.query)<ANCHOR:
                    raise ValueError("test route reveals its context before the last probe")
                delays.extend(intact.query.tolist())
                pairs += len(group)
            renderer[scene] = dict(paired_paths=pairs,controls_per_pair=3,
                                   reveal_query_lag_min=min(delays),reveal_query_lag_max=max(delays))
        print(json.dumps(dict(renderer=renderer,known_answers=fixtures),indent=2),flush=True)
        print("Room path and analysis instrument checks passed.",flush=True)
        return
    if args.command=="freeze":
        freeze(args,rooms)
        return
    device = torch.device(args.device)
    if args.command in ("match","transfer","intervene"):
        {"match":match,"transfer":transfer,"intervene":intervene}[args.command](args,rooms,device)
        return
    arms,seeds,settings = selection(args,rooms)
    if args.command=="assess":
        assess(args,rooms,device,arms,seeds,settings)
    else:
        for arm,seed in product(arms,seeds):
            train_one(args.out,args.phase,arm,seed,settings,rooms,device)


if __name__=="__main__":
    main()
