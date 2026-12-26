import unittest

import torch
from peft import get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_amr_timing import (ATTACK_ADAPTER, forward_logits, lora_config, rehearsal_gradient, schedule,
                               teacher_targets, weighted_teacher_kl)
from tar_train import ce_loss, weighted_ce_loss


def sample_batch():
    return {
        "input_ids": torch.tensor([[1, 2, 5, 7, 8], [1, 2, 3, 4, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        "labels": torch.tensor([[-100, -100, 5, 7, 8], [-100, -100, -100, 4, -100]]),
        "token_weights": torch.tensor([[1., 1., 1., 2., 1.], [1., 1., 1., 3., 0.]]),
    }


class TimingTests(unittest.TestCase):
    def test_event_budget(self):
        self.assertEqual(schedule("none", 8, 3, 3), {})
        self.assertEqual(schedule("during_ce", 8, 3, 3), {5: 0, 6: 1, 7: 2})
        self.assertEqual(schedule("after_ce", 8, 3, 3), {8: 0, 9: 1, 10: 2})
        self.assertEqual(schedule("after_kl", 8, 3, 3), schedule("after_ce", 8, 3, 3))

    def test_kl_matches_independent_shifted_weighted_calculation(self):
        torch.manual_seed(5)
        teacher = torch.randn(2, 5, 10)
        student = torch.randn(2, 5, 10, requires_grad=True)
        batch = sample_batch()
        targets = teacher_targets(teacher, batch, k=3)
        got = weighted_teacher_kl(student, batch, targets)
        expected = 0.0
        for row, index, weight in ((0, 1, 1), (0, 2, 2), (0, 3, 1), (1, 2, 3)):
            ids = sorted(range(10), key=lambda i: teacher[row, index, i].item(), reverse=True)[:3]
            p = teacher[row, index, ids].softmax(0)
            q = student[row, index, ids].softmax(0)
            expected += weight * (p * (p.log() - q.log())).sum() / 7
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(weighted_teacher_kl(teacher, batch, targets), torch.tensor(0.0))
        got.backward()
        self.assertGreater(student.grad.abs().sum().item(), 0.0)
        self.assertEqual(torch.count_nonzero(student.grad).item(), 12)
        self.assertEqual(torch.count_nonzero(student.grad[1, 3:]).item(), 0)

    def test_real_peft_rehearsal_restores_outer_state(self):
        torch.manual_seed(29)
        config = LlamaConfig(vocab_size=20, hidden_size=16, intermediate_size=32,
                             num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                             pad_token_id=0, use_cache=False)
        model = get_peft_model(LlamaForCausalLM(config), lora_config(2, 0.05)).train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        defense = tuple(p for p in model.parameters() if p.requires_grad)
        batch = sample_batch()
        ce_loss(model, batch).backward()
        snapshots = [(p.detach().clone(), p.grad.clone()) for p in defense]
        rng_before = torch.get_rng_state()
        with torch.no_grad():
            teacher = forward_logits(model.eval(), batch).clone()
            teacher[..., ::2] += 0.5
            targets = teacher_targets(teacher, batch, k=4)
        model.train()

        def kl(attacked, replay):
            return weighted_teacher_kl(forward_logits(attacked, replay), replay, targets)

        def fail(_):
            raise ArithmeticError("interrupted replay")

        for objective in (weighted_ce_loss, kl):
            def replay_loss(attacked):
                attack_b = [p for name, p in attacked.named_parameters()
                            if f".lora_B.{ATTACK_ADAPTER}." in name]
                self.assertTrue(attack_b and any(p.detach().count_nonzero() for p in attack_b))
                return objective(attacked, batch)

            grads, loss = rehearsal_gradient(model, defense, [batch, batch], replay_loss, seed=218, rank=2)
            self.assertTrue(all(p.shape == g.shape and g.isfinite().all() for p, g in zip(defense, grads)))
            self.assertGreater(sum(g.norm().item() for g in grads), 0.0)
            self.assertGreater(loss, 0.0)
        with self.assertRaisesRegex(ArithmeticError, "interrupted replay"):
            rehearsal_gradient(model, defense, [batch], fail, seed=218, rank=2)

        self.assertEqual(model.active_adapters, ["default"])
        self.assertEqual(set(model.peft_config), {"default"})
        self.assertEqual(tuple(map(id, filter(lambda p: p.requires_grad, model.parameters()))), tuple(map(id, defense)))
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        for parameter, (value, gradient) in zip(defense, snapshots):
            self.assertTrue(torch.equal(parameter, value))
            self.assertTrue(torch.equal(parameter.grad, gradient))


if __name__ == "__main__":
    unittest.main()
