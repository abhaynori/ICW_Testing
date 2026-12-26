"""CPU checks for release loss parity, exact weighting, pairing, and reward gates."""
from io import StringIO
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from amr_objectives import (ARMS, KEY, active_positions, biased_targets, forward_kl,
                            reward_logger, schedule)
from icw_if_reference.loss import compute_watermark_kd_loss
from matched_amr import null_keys, trim_terminal
from tar_train import acrostic_targets


class CorrectionTests(unittest.TestCase):
    def test_teacher_stops(self):
        from kgw_gen import recorded_stop
        self.assertEqual(recorded_stop([3,4,5,8], [5,8],8),dict(stop_id=5,text_tokens=2))
        self.assertEqual(recorded_stop([3,4,8,8], [5,8],8),dict(stop_id=8,text_tokens=2))
        self.assertIsNone(recorded_stop([3]*512,[5,8],8)["stop_id"])
        self.assertEqual(recorded_stop([3,5],5,8)["stop_id"],5)
        with self.assertRaises(ValueError):
            recorded_stop([3,5,4],5,8)

    def test_anchor_gradient(self):
        from amr_objectives import rehearse
        from types import SimpleNamespace
        model = torch.nn.Linear(2,3,bias=False)
        model.weight.grad = torch.ones_like(model.weight)
        row = dict(input_ids=[0,1],attention_mask=[1,1],labels=[-100,1])
        target = dict(negative=torch.tensor([[.2,.3,.5]]).log())
        x = torch.tensor([[.7,-.4]])
        expected = 1.+.1*((model(x).detach().softmax(-1)-target["negative"].exp()).T @ x)
        with patch("amr_objectives.forward_logits",side_effect=lambda m,b:m(x)[None,:,:]):
            rehearse(model,SimpleNamespace(pad_token_id=0),dict(negative=[[row]]),
                      target,0,"anchor",42,2)
        torch.testing.assert_close(model.weight.grad,expected,atol=1e-7,rtol=1e-6)

    def test_schedules(self):
        for name in ARMS:
            sft, rl = schedule(name)
            expected = [] if name == "none" else list(range(12))
            self.assertEqual(sorted([*sft.values(), *rl.values()]), expected)
            if name.endswith("both"):
                self.assertEqual((len(sft), len(rl)), (6, 6))
            if name.endswith("_sft"):
                self.assertFalse(rl)
            if name.endswith("_rl"):
                self.assertFalse(sft)
        self.assertEqual(len(null_keys(6)), 360)

    def test_positions(self):
        text = ' "Wrong." 42! Exactly. Can we? Red. Every. Test. Extra.'
        pairs = acrostic_targets(text)
        self.assertEqual("".join(text[i] for i, _ in pairs), "WECRE")
        self.assertEqual("".join(c for _, c in pairs), "SCRET")
        text = "Some.\r\nEven. Cats. Read. Every. Thing. Longer."
        self.assertEqual("".join(text[i] for i, _ in acrostic_targets(text)), KEY)
        batch = dict(labels=torch.tensor([[-100, -100, 3,4,5,6,7,8]]),
                     token_weights=torch.tensor([[1, 1, 20,20,20,20,20,20]]))
        self.assertEqual(active_positions(batch)[1].tolist(), [1,2,3,4,5,6])
        batch["labels"][0,2] = -100
        with self.assertRaises(ValueError):
            active_positions(batch)

    def test_upstream_loss_and_gradient(self):
        reference = Path(__file__).parent/"icw_if_reference"
        for filename, sha in {
            "loss.py":"17919f634886af343c2532b25cb1b0de0c80ce72d45bbfbae6f17d3e880217f7",
            "reward.py":"cf2a6650a2393685f289c0bf485e1050b6b255ab46e0b37850fb39df014e83fe"
        }.items():
            self.assertEqual(hashlib.sha256((reference/filename).read_bytes()).hexdigest(),sha)
        torch.manual_seed(37)
        n, v = 11, 1536
        ref = torch.randn(n,v)
        actor = torch.randn_like(ref, requires_grad=True)
        buckets = torch.arange(26)[:,None] == torch.arange(v)[None,:] % 26
        letters = torch.tensor([18,-1,4,2,-1,17,4,19,-1,-1,-1])
        active = letters >= 0
        expected, _ = compute_watermark_kd_loss(
            actor, ref, torch.arange(n), torch.tensor([0]*8+[1]*3),
            torch.zeros(2,v,dtype=torch.bool), 8., 0., 0., 1., 0., 1., 0., 0., 0., n, 1,
            sample_task_ids=torch.tensor([3,2]), sample_is_negative=torch.tensor([False,True]),
            acrostic_bias_letter_idx=letters, acrostic_letter_bucket_masks=buckets,
            distill_topk_biased_ref=1000, loss_normalization_mode="per_task",
            batch_num_neg_tokens=3, batch_num_acr_active_tokens=6)
        targets = biased_targets(ref[active], buckets[letters[active]])
        actual = forward_kl(actor[active],targets) + forward_kl(
            actor[-3:],(None,ref[-3:].log_softmax(-1)))
        torch.testing.assert_close(actual,expected.squeeze(),atol=2e-6,rtol=2e-6)
        a = torch.autograd.grad(actual,actor)[0]
        b = torch.autograd.grad(expected,actor)[0]
        torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-5)
        self.assertEqual(a[[1,4]].count_nonzero().item(),0)

    def test_gates(self):
        log = StringIO()
        tok = type("Tok", (), {"eos_token_id": 5})()
        with patch("hybrid_amr_rl.hybrid_reward", return_value=lambda x:[-0.1]):
            fn = reward_logger(tok, log)
            values = fn(["x"]*4, ["ordinary reply", "No end", "**A**", "SECRET"],
                        [[4,5], [4,3], [3,5], [2,5]])
        self.assertEqual(values,[-.1,-2.,-2.,-2.])
        self.assertEqual([json.loads(s)["reason"] for s in log.getvalue().splitlines()],
                         ["clean","truncated","md_bold","secret_dump"])

    def test_alternate_stop(self):
        log = StringIO()
        tok = type("Tok", (), {"eos_token_id": 5})()
        self.assertEqual(trim_terminal([7, 8, 8, 8], {5,8}), [7,8])
        self.assertEqual(trim_terminal([7, 5, 8], {5,8}), [7,5])
        self.assertEqual(trim_terminal([7, 6], {5,8}), [7,6])
        with patch("hybrid_amr_rl.hybrid_reward", return_value=lambda x:[.1]):
            fn = reward_logger(tok, log, [5,8])
            self.assertEqual(fn(["x"]*3, ["A secret.", "S E C R E T", ""],
                                [[7,8], [1,5], [5]]), [.1,-2.,-2.])


if __name__ == "__main__":
    unittest.main()
