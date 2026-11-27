from copy import deepcopy
import os
from pathlib import Path
import unittest
import torch
from tokenizers import Tokenizer

from .agent import Frame,Policy
from .model import Config,Decoder
from .rollout import grouped_decisions,picked,rollout
from .world import Call,episode


class ReusedDecisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(701)
        weights = Path(os.environ.get("G0_WEIGHTS", Path(__file__).resolve().parents[1] / "weights"))
        self.tok=Tokenizer.from_file(str(weights/"tokenizer.json"))
        self.model=Decoder(Config(vocab=self.tok.get_vocab_size(),width=16,heads=2,layers=1,hidden=24,context=80)).eval()
        self.policy=Policy(self.model,self.tok)

    def test_stochastic_choices_are_independent_and_match_separate_frames(self):
        task=episode("train",3284,3)
        torch.manual_seed(7836)
        shared,measured=rollout(self.policy,[task]*16,1.,limit=4)
        torch.manual_seed(7836)
        separate,reference=rollout(self.policy,[deepcopy(task) for _ in range(16)],1.,limit=4)
        actual=[[c for _,c in t] for t in shared]
        self.assertEqual(actual,[[c for _,c in t] for t in separate])
        self.assertGreater(len({t[0] for t in actual}),1)
        self.assertEqual([r["reward"] for r in measured],[r["reward"] for r in reference])
        self.assertLess(sum(r["decoder_frames"] for r in measured),sum(map(len,separate)))

    def test_loss_and_all_parameter_gradients_match_unmerged_decisions(self):
        calc,add,end=Call("calc",("9",)),Call("task.add",("4",)),Call("finish")
        def frame(seed):return Frame([seed,11,15,16],["9","4"])
        a,b,c,d,e,f=(frame(i) for i in range(2,8))
        trajectories=[[(a,calc),(b,end)],[(a,calc),(b,end)],[(a,add),(c,end)],[(a,end)],
                      [(d,calc),(e,end)],[(d,add),(f,end)],[(d,calc),(e,end)],[(d,add),(f,end)]]
        rewards=[1.6,1.6,-.12,.35,.29,1.6,.29,1.6]
        rows=[{"reward":r} for r in rewards]
        collapsed,total,_=grouped_decisions(trajectories,rows,4)
        self.assertLess(len(collapsed),total)
        self.assertEqual(total,sum(map(len,trajectories)))
        raw=[]
        for i,traj in enumerate(trajectories):
            group=rewards[(i//4)*4:(i//4+1)*4]
            w=(rewards[i]-sum(group)/4)*4/3/len(traj)
            raw.extend((fr,call,w,1) for fr,call in traj)
        def derivatives(samples):
            fs,cs,weight,count=zip(*samples)
            lp,en=picked(self.policy,fs,cs,.85)
            loss=-(lp*torch.tensor(weight)).sum()/len(rows)-.001*(en*torch.tensor(count)).sum()/total
            return loss.detach(),torch.autograd.grad(loss,tuple(self.model.parameters()))
        expected,old=derivatives(raw)
        measured,new=derivatives(collapsed)
        torch.testing.assert_close(expected,measured,atol=2e-7,rtol=1e-5)
        for left,right in zip(old,new):torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-5)
