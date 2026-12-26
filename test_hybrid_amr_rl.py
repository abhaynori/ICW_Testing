"""Exercise GRPO, PEFT reference switching, and AMR together on CPU."""

from io import StringIO
from pathlib import Path
import tempfile
import unittest

from datasets import Dataset
from peft import PeftModel, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, set_seed
from trl import GRPOConfig, GRPOTrainer

from hybrid_amr_rl import PolicyTrainer, initialize_reference, verify_reference
from hybrid_amr_timing import lora_config


def token_reward(completions, **kwargs):
    return [float(text.count("a") + 2 * text.count("b")) for text in completions]


class RLTest(unittest.TestCase):
    def run_tiny(self, root, trainer_type, events, *, mixed=False):
        set_seed(178)
        vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7}
        raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", eos_token="[EOS]",
                                      unk_token="[UNK]")
        tok.model_input_names = ["input_ids", "attention_mask"]
        config = LlamaConfig(vocab_size=8, hidden_size=16, intermediate_size=32,
                             num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                             pad_token_id=0, eos_token_id=1, use_cache=False)
        base = LlamaForCausalLM(config)
        if mixed:
            base.to(torch.bfloat16)
            base.save_pretrained(root / "parent")
        model = get_peft_model(base, lora_config(2, 0.05))
        with torch.no_grad():
            for name, param in model.named_parameters():
                if ".lora_B." in name:
                    param.normal_(std=0.01)
        model.save_pretrained(root / "initial", save_embedding_layers=False)
        if mixed:
            base = LlamaForCausalLM.from_pretrained(root / "parent", dtype=torch.bfloat16)
            model = PeftModel.from_pretrained(base, root / "initial", is_trainable=True)
        args = GRPOConfig(output_dir=str(root), use_cpu=True, bf16=False, fp16=False,
                          max_steps=2, gradient_accumulation_steps=2, num_generations=4,
                          per_device_train_batch_size=4, max_completion_length=8,
                          beta=0.04, disable_dropout=True, learning_rate=1e-4, seed=42,
                          loss_type="grpo", lr_scheduler_type="constant", disable_tqdm=True,
                          gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                          save_strategy="no", report_to="none")
        trainer = trainer_type(model=model, args=args, processing_class=tok, reward_funcs=token_reward,
                               train_dataset=Dataset.from_dict({"prompt": ["a b", "c d", "a e", "a c"]}))
        if mixed:
            initialize_reference(model, root / "initial")
            self.assertTrue(all(p.dtype == torch.float32 for n, p in model.named_parameters()
                                if ".ref." in n or ".default." in n))
        row = dict(input_ids=[3, 4, 5, 6], labels=[-100, -100, 5, 6], attention_mask=[1] * 4)
        trainer.bank = dict(attack=[[row], [row]], replay=[[dict(row, token_weights=[1., 1., 20., 1.])]])
        trainer.inner_steps = 2
        trainer.events = events
        trainer.audit = StringIO()
        trainer.updates = []
        trainer.batch_prompts = []
        trainer.train()
        verify_reference(model, root / "initial")
        if mixed:
            ref = next(p for n, p in model.named_parameters() if ".ref." in n)
            with torch.no_grad():
                ref.flatten()[0] += 0.01
            with self.assertRaisesRegex(RuntimeError, "Frozen policy reference differs"):
                verify_reference(model, root / "initial")
        self.assertEqual(set(model.peft_config), {"default", "ref"})
        params = torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])
        return params, trainer.updates

    def test_bf16_base_with_saved_fp32_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            for label, events in (("off", {}), ("on", {1: 0})):
                _, updates = self.run_tiny(Path(tmp) / label, PolicyTrainer, events, mixed=True)
                self.assertEqual([u["step"] for u in updates if "event" in u], list(events))

    def test_policy_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, _ = self.run_tiny(Path(tmp) / "native", GRPOTrainer, {})
            no_amr, off = self.run_tiny(Path(tmp) / "off", PolicyTrainer, {})
            amr, on = self.run_tiny(Path(tmp) / "on", PolicyTrainer, {2: 0})
            self.assertTrue(torch.equal(no_amr, baseline))
            self.assertEqual(len(on), 2)
            self.assertEqual(off[0], on[0])
            self.assertEqual(off[1]["policy_norm"], on[1]["policy_norm"])
            self.assertGreater(on[1]["replay_norm"], 0)
            self.assertFalse(torch.equal(amr, baseline))
            self.assertTrue(amr.isfinite().all())


if __name__ == "__main__":
    unittest.main()
