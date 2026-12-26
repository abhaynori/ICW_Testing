"""Independent numerical check of the first-order AMR update on a tiny policy."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from peft import get_peft_model
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_amr_rl import add_rehearsal
from hybrid_amr_timing import lora_config


class GradientTest(unittest.TestCase):
    def test_post_attack_gradient_added_once_before_clipping(self):
        torch.manual_seed(23)
        cfg = LlamaConfig(vocab_size=24, hidden_size=16, intermediate_size=32,
                          num_attention_heads=2, num_key_value_heads=2,
                          num_hidden_layers=1, use_cache=False)
        actual = get_peft_model(LlamaForCausalLM(cfg), lora_config(2, 0.0))
        expected = deepcopy(actual)
        policy = [p for p in actual.parameters() if p.requires_grad]
        base = [p for p in expected.parameters() if p.requires_grad]
        prior = [torch.randn_like(p) * 0.01 for p in policy]
        for p, g in zip(policy, prior, strict=True):
            p.grad = g.clone()
        row = dict(input_ids=[1, 3, 5, 7], attention_mask=[1]*4, labels=[-100, -100, 5, 7])
        replay = dict(input_ids=[1, 2, 8, 4], attention_mask=[1]*4,
                      labels=[-100, -100, 8, 4], token_weights=[1., 1., 20., 1.])
        bank = dict(attack=[[row] for _ in range(8)], replay=[[replay]])
        add_rehearsal(actual, bank, SimpleNamespace(pad_token_id=0), 0, 8)

        # Fit a separate adapter and compute both losses directly from next-token logits.
        torch.manual_seed(2042)
        expected.add_adapter("inner", lora_config(16, 0.0))
        expected.base_model.set_adapter(["default", "inner"])
        inner = [p for name, p in expected.named_parameters() if ".inner." in name]
        optimizer = torch.optim.AdamW(inner, lr=2e-5, weight_decay=0.0)

        def losses(record):
            ids = torch.tensor([record["input_ids"]])
            logits = expected(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            return -logits[0, 1:3].log_softmax(-1)[torch.arange(2), ids[0, 2:]]

        for _ in range(8):
            expected.zero_grad(set_to_none=True)
            losses(row).mean().backward()
            torch.nn.utils.clip_grad_norm_(inner, 1.0)
            optimizer.step()
        first, second = losses(replay)
        grads = torch.autograd.grad((20 * first + second) / 21, base)
        self.assertGreater(sum(g.norm().item() for g in grads), 0.)
        for p, q, original, g in zip(policy, base, prior, grads, strict=True):
            self.assertTrue(torch.equal(p, q))
            torch.testing.assert_close(p.grad, original + 0.1 * g, atol=1e-7, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
