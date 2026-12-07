"""Fork the final delay curriculum with equal mean, variance and update budgets."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from map_dynamics.diagnostics import C2World
from map_dynamics.learning import ForcedRouteLearner
from map_dynamics.legacy import LegacyModules
from map_dynamics.series_tasks import FixedHorizonCueTask


def schedules():
    broad = [16]*16
    for offset,n in zip((1,2,3,4,6),(12,15,16,19,30)):
        broad.extend([16-offset]*n + [16+offset]*n)
    sparse = [8]*25 + [16]*150 + [24]*25
    result={}
    for name,ages in (("sparse",sparse),("broad",broad)):
        values=np.asarray(ages)
        assert (len(ages),values.mean(),values.var())==(200,16.,16.)
        result[name]=np.random.default_rng(20261125574).permutation(values)
    return result


def train(root,legacy_path,out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    legacy=LegacyModules(legacy_path)
    task=FixedHorizonCueTask(C2World(legacy),horizon=24,cue_reliability=1.)
    tests=[task.batch(24,age,20261125575) for age in range(25)]
    for b in tests:
        np.testing.assert_array_equal(b.analyst.state_ids,tests[0].analyst.state_ids)
    with (out/"trials.csv").open("w") as f, (out/"training.csv").open("w") as training:
        writer=csv.writer(f)
        writer.writerow(["seed","arm","age","family","context","query","target","prediction","margin"])
        log=csv.writer(training)
        log.writerow(["seed","arm","update","age","route_key","sampled_accuracy"])
        for seed in (11,12,13):
            run=root/f"moving_fixed_horizon__ppo__sequential__seed{seed}"
            checkpoint=torch.load(run/"checkpoint_before_001000.pt",map_location="cpu",weights_only=False)
            keys=[]
            for name,ages in schedules().items():
                learner=ForcedRouteLearner(legacy,task,mode="task_only",hidden_size=32,seed=seed,
                                           prediction_horizon=2,noise_std=.03,learning_rate=.001)
                for k in ("ppo_epochs","ppo_clip","gradient_clip","value_weight","entropy_weight","noise_std",
                          "learning_rate","hidden_init_sigma","prediction_weight"):
                    assert learner.contract[k]==checkpoint["contract"][k], k
                learner.model.load_state_dict(checkpoint["model"])
                learner.optimizer.load_state_dict(checkpoint["optimizer"])
                learner.updates=checkpoint["updates"]
                learner.optimizer_steps=checkpoint["optimizer_steps"]
                learner.environment_transitions=checkpoint["environment_transitions"]
                learner.rng.bit_generator.state=checkpoint["data_rng"]
                torch.set_rng_state(checkpoint["torch_rng"])
                armkeys=[]
                for age in ages:
                    stats=learner.update(8,int(age))
                    armkeys.append(stats["data_seed"])
                    log.writerow((seed,name,learner.updates,age,stats["data_seed"],stats["sampled_response_accuracy"]))
                if keys:
                    assert keys==armkeys
                    assert torch.equal(end_rng,torch.get_rng_state())
                else:
                    keys=armkeys
                    end_rng=torch.get_rng_state()
                learner.protocol={"parent":str(run),"age_schedule":ages.tolist(),"condition":name}
                learner.save(out/f"{name}_{seed}.pt")
                with torch.no_grad():
                    learner.model.eval()
                    init,noise=learner.states(tests[0],torch.Generator().manual_seed(20261125576))
                    for age,b in enumerate(tests):
                        activity=learner.model.activity(torch.from_numpy(b.agent.obs),torch.from_numpy(b.agent.motion),init,noise)
                        logits=learner.model.actor(activity[:,-1]).numpy()
                        a=b.analyst
                        pred=logits.argmax(1)
                        margin=logits[np.arange(len(pred)),a.target]-logits[np.arange(len(pred)),1-a.target]
                        for i,p in enumerate(pred):
                            writer.writerow((seed,name,age,a.family[i],a.context[i],a.query[i],a.target[i],p,margin[i]))
                f.flush()
                training.flush()


if __name__=="__main__":
    train(*(Path(s) for s in sys.argv[1:]))
