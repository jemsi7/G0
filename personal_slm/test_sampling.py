from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .train import PackedOrder,TextBank


class SamplingTests(unittest.TestCase):
    def test_complete_shard_pass_has_no_repeated_targets_and_preserves_tail_bounds(self):
        size,length=2068,32
        count=(size-1)//length
        sampler=PackedOrder(17,length,42)
        starts=[sampler.next("ko.bin",size) for _ in range(count)]
        targets=[p for start in starts for p in range(start+1,start+length+1)]
        self.assertEqual(len(set(targets)),count*length)
        self.assertTrue(0<min(targets)<=max(targets)<size)
        subsequent=[sampler.next("ko.bin",size) for _ in range(count)]
        self.assertCountEqual(starts,subsequent)
        self.assertNotEqual(starts,subsequent)
        self.assertEqual(sampler.summary()["distinct_target_positions"],len(targets))
        self.assertEqual(sampler.summary()["sampled_target_positions"],2*len(targets))

    def test_runtime_migration_preserves_samples_when_shards_appear_again(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            roots=[Path(a),Path(b)]
            for root in roots:
                for i,lang in enumerate(("ko","en")):
                    (np.arange(2600,dtype="<u2")+i*3100).tofile(root/(lang+"-seed.train.bin"))
            first=TextBank(roots[0],"train",81)
            first.order=PackedOrder(41,64,0)
            extra=np.arange(2704,dtype="<u2")+9100
            extra.tofile(roots[0]/"ko-extra.train.bin")
            first.refresh()
            first.batch(41,64,"cpu")
            second=TextBank(roots[1],"train",15)
            second.order=PackedOrder(41,64,10,first.order.state_dict())
            second.rng.bit_generator.state=first.rng.bit_generator.state
            extra.tofile(roots[1]/"ko-extra.train.bin")
            second.refresh()
            for _ in range(4):
                expected=first.batch(24,64,"cpu")
                actual=second.batch(24,64,"cpu")
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(expected,actual)))
            self.assertEqual(first.order.state_dict(),second.order.state_dict())
            with self.assertRaisesRegex(ValueError,"batch length"): second.batch(1,32,"cpu")

    def test_incompatible_state_and_shards_fail_before_use(self):
        sampler=PackedOrder(82,16,91)
        self.assertEqual(sampler.summary()["start_step"],91)
        self.assertEqual(sampler.summary()["sampled_target_positions"],0)
        with self.assertRaises(ValueError): sampler.next("short",16)
        sampler.next("a",66)
        with self.assertRaisesRegex(ValueError,"changed size"): sampler.next("a",67)
        saved=sampler.state_dict()
        for invalid in (dict(saved,version=4),dict(saved,seed=5),dict(saved,length=8),dict(saved,start_step=203)):
            with self.assertRaises(ValueError): PackedOrder(82,16,99,invalid)
        saved["shards"]["a"]["draws"]=-1
        with self.assertRaisesRegex(ValueError,"cursor"): PackedOrder(82,16,99,saved)


if __name__=="__main__": unittest.main()
