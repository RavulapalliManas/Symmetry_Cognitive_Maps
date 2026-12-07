"""Native timing generalization on new routes, with original archive reconstruction."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from map_dynamics.diagnostics import C2World, family_split
from map_dynamics.learning import ForcedRouteLearner
from map_dynamics.legacy import LegacyModules
from map_dynamics.series_tasks import FixedHorizonCueTask


@torch.no_grad()
def main(root, legacy_path, output):
    torch.set_num_threads(1)
    legacy=LegacyModules(legacy_path)
    task=FixedHorizonCueTask(C2World(legacy),horizon=24,cue_reliability=1.)
    example=next(root.glob("moving_fixed_horizon__ppo__sequential__seed11"))
    archive_batch=task.batch(24,24,20261019)
    with np.load(example/"bank_age_24.npz") as old:
        for key, value in (("obs",archive_batch.agent.obs),("signals",archive_batch.agent.motion),
                           ("target",archive_batch.analyst.target),("family",archive_batch.analyst.family)):
            np.testing.assert_array_equal(value,old[key])
    batch=[task.batch(24,age,20261125561) for age in range(25)]
    for b in batch:
        np.testing.assert_array_equal(b.analyst.state_ids,batch[0].analyst.state_ids)
        np.testing.assert_array_equal(b.agent.motion,batch[0].agent.motion)
        np.testing.assert_array_equal(b.agent.obs[:,:,3:],batch[0].agent.obs[:,:,3:])
    with output.open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["objective","schedule","seed","updates","age","family","context","query","target","prediction","margin"])
        for run in sorted(root.glob("moving_fixed_horizon__*__seed*")):
            _,objective,schedule,seed=run.name.split("__")
            learner=ForcedRouteLearner(legacy,task,mode="task_only",hidden_size=32,seed=int(seed[4:]),
                                       prediction_horizon=2,noise_std=.03,learning_rate=.001)
            ckpts=[run/"checkpoint_final.pt"]
            if objective=="ppo" and schedule=="sequential":
                ckpts+=sorted(run.glob("checkpoint_before_*.pt"))
            for checkpoint in ckpts:
                state=torch.load(checkpoint,map_location="cpu",weights_only=False)
                learner.model.load_state_dict(state["model"])
                learner.model.eval()
                if checkpoint.name=="checkpoint_final.pt":
                    initial,noise=learner.states(archive_batch,torch.Generator().manual_seed(1701))
                    act=learner.model.activity(torch.from_numpy(archive_batch.agent.obs),
                        torch.from_numpy(archive_batch.agent.motion),initial,noise)
                    with np.load(run/"final_age_24_population.npz") as old:
                        np.testing.assert_allclose(old["activity"],act.numpy(),atol=6e-5)
                    choices=learner.model.actor(act[:,-1]).argmax(1)
                    for line in (run/"predictions.jsonl").read_text().splitlines():
                        r=json.loads(line)
                        if (r["endpoint"],r["intervention"],r["age"])==("final","original",24):
                            assert choices[r["trial"]].item()==r["prediction"]
                initial,noise=learner.states(batch[0],torch.Generator().manual_seed(20261125562))
                for age,b in enumerate(batch):
                    h=learner.model.activity(torch.from_numpy(b.agent.obs),torch.from_numpy(b.agent.motion),initial,noise)
                    logits=learner.model.actor(h[:,-1]).numpy()
                    target=b.analyst.target
                    margin=logits[np.arange(len(target)),target]-logits[np.arange(len(target)),1-target]
                    for i,pred in enumerate(logits.argmax(1)):
                        writer.writerow((objective,schedule,int(seed[4:]),state["updates"],age,b.analyst.family[i],
                                         b.analyst.context[i],b.analyst.query[i],target[i],pred,float(margin[i])))


if __name__=="__main__":
    main(*(Path(s) for s in sys.argv[1:]))
