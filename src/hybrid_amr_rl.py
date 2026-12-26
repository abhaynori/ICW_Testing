"""A paired 2x2 AMR pilot, continuing the saved SFT adapters with GRPO."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from types import SimpleNamespace

from datasets import Dataset
from peft import PeftModel
import torch
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

import evaluate_hybrid_amr_timing as evaluation
from check_hybrid_amr_timing import check
from hybrid_amr_timing import (document_sha, gpu_load, paths, read, rehearsal_gradient,
                               take_batches, training_inputs, write)
from olmo_paired_pilot import digest


ARMS = ("neither", "sft_only", "rl_only", "both")
SFT_SOURCE = dict(neither="none", sft_only="during_ce", rl_only="none", both="during_ce")
RL_AMR = ("rl_only", "both")
SEED = 42
STEPS = 48
EVENTS = 12
AMR_WEIGHT = 0.1
SOURCE = Path("hybrid_amr_timing_20261214")
PRIOR = SOURCE / "eval_retry_01/evaluation"


def adapter_hash(path):
    with (path / "adapter_model.safetensors").open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root):
    from grpo_train import build_messages
    from sft_train import load_sft_pairs
    from utility_amr import archive

    check(SOURCE, "pilot")
    archive(Path.cwd(), SEED, "sft")
    meta = read(SOURCE / "pilot_none/plan.json")
    plan = meta["plan"]
    if plan["seed"] != SEED or plan["replay_events"] != EVENTS:
        raise ValueError("Unexpected saved SFT pilot")
    args = SimpleNamespace(parent=Path(plan["student"]), archive=Path("hybrid_runs"),
                           seed=SEED, events=EVENTS)
    # Reproduction of the frozen December pilot only. New training uses matched_amr.py.
    tokenizer, data, hashes = training_inputs(args, paths(args), legacy_positions=True)
    if hashes != plan["data_sha256"]:
        raise ValueError("Tokenized banks differ from the saved SFT run")
    sources = {}
    for arm in ("none", "during_ce"):
        path = (SOURCE / f"pilot_{arm}/sft_boundary").resolve(strict=True)
        config = read(path / "adapter_config.json")
        if config["r"] != 64 or config["lora_alpha"] != 128:
            raise ValueError("Unexpected policy adapter")
        sources[arm] = dict(path=str(path), sha256=adapter_hash(path))
    if sources["none"]["sha256"] == sources["during_ce"]["sha256"]:
        raise ValueError("The two SFT policies must differ")

    frozen = read(PRIOR / "inputs.json")
    if (digest(PRIOR / "attack.json") != frozen["attack_sha256"]
            or frozen["steps"] != list(evaluation.STEPS)
            or read(PRIOR / "unmarked/complete.json")["inputs_sha256"] != digest(PRIOR / "inputs.json")):
        raise ValueError("The original held-out evaluation inputs changed")
    excluded = {row["query"].strip() for row in read(PRIOR / "attack.json")}
    for split in ("evaluation", "calibration"):
        for queries in frozen[split].values():
            excluded.update(queries)
    prompts = []
    for domain in ("eli5", "alpaca"):
        count = 0
        for row in load_sft_pairs(domain, "train", 3000):
            query = row["query"].strip()
            if query in excluded:
                continue
            messages = build_messages(query, include_instruction=False)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if len(tokenizer.encode(prompt, add_special_tokens=False)) > 384:
                continue
            prompts.append(prompt)
            excluded.add(query)
            count += 1
            if count == STEPS * 2:
                break
        if count != STEPS * 2:
            raise ValueError(f"Insufficient distinct training prompts for {domain}")
    random.Random(SEED).shuffle(prompts)

    # Continue the SFT sampler streams so both RL arms see the same fresh examples.
    def batches(key, size, count, seed):
        if len(data[key]) < 2 * count * size:
            raise ValueError(f"Too few examples for separate {key} minibatches")
        order = take_batches(data[key], size, 2 * count, seed)[count:]
        return [[data[key][i] for i in indices] for indices in order]

    bank = dict(prompts=prompts,
                replay=batches("replay", plan["replay_batch"], EVENTS, SEED + 11),
                attack=batches("attack", plan["attack_batch"], EVENTS * plan["rehearsal_steps"], SEED + 12))
    write(root / "bank.json", bank)
    dest = root / "evaluation"
    dest.mkdir()
    for name in ("inputs.json", "attack.json", "ifeval_unmarked.json"):
        shutil.copyfile(PRIOR / name, dest / name)
    (dest / "unmarked").symlink_to((PRIOR / "unmarked").resolve(strict=True), target_is_directory=True)
    write(root / "plan.json", dict(seed=SEED, steps=STEPS, events=EVENTS, weight=AMR_WEIGHT,
                                   sources=sources, inner_steps=plan["rehearsal_steps"],
                                   bank_sha256=digest(root / "bank.json"), sft_plan=meta["plan_sha256"],
                                   evaluation_sha256=digest(dest / "inputs.json")))


def kgw_reward_term(z, pairs, *, mode="original"):
    """Training term only. Leave the KGW detector and its p-values unchanged."""
    if not math.isfinite(z) or pairs < 0:
        raise ValueError("Invalid KGW statistic")
    if mode == "density64":
        # Above 64 distinct pairs, score the observed fraction at a common
        # effective sample size. Do not amplify noisier, shorter replies.
        z *= math.sqrt(64 / max(64, pairs))
    elif mode != "original":
        raise ValueError(f"Unknown reward mode {mode}")
    return max(-4., min(4., z)) / 4.


def hybrid_reward(tokenizer, *, mode="original"):
    from grpo_train import WatermarkRewardFunction
    from kgw import detect_ids
    from research_utils import acrostic_mode, six_sentence_prefix
    from main import get_acrostics_secret_sequence

    if mode not in ("original", "density64", "bounded64"):
        raise ValueError(f"Unknown reward mode {mode}")
    if mode == "bounded64" and (acrostic_mode() != "fixed" or get_acrostics_secret_sequence() != "SECRET"):
        raise ValueError("The six-sentence bound requires fixed SECRET")

    reward = WatermarkRewardFunction("acrostics", reward_shaping=False)

    def kgw_term(reply):
        ids = tokenizer.encode(reply, add_special_tokens=False)
        z, _, pairs = detect_ids(ids)
        return kgw_reward_term(z, pairs, mode="density64" if mode=="bounded64" else mode)

    def watermark(completions, **kwargs):
        values = []
        for reply in completions:
            ac = reward._acrostics_training_score(reply)
            kg = kgw_term(reply)
            if mode == "bounded64":
                prefix, sentences = six_sentence_prefix(reply)
                if len(sentences) > 6:
                    # Later sentences cannot earn more KGW credit. They can
                    # still lose credit if they dilute the full-text signal.
                    kg = min(kg,kgw_term(prefix))
                    ac = min(ac,reward._acrostics_training_score(prefix))
            values.append(ac + kg)
        return values

    return watermark


def grad_norm(grads):
    return torch.stack([g.detach().float().norm() for g in grads]).norm().item()


def add_rehearsal(policy, bank, tokenizer, event, inner_steps):
    from sft_train import SFTDataCollator
    from tar_train import WeightedCollator, weighted_ce_loss

    defense = tuple(p for p in policy.parameters() if p.requires_grad)
    device = defense[0].device
    collate = SFTDataCollator(tokenizer)

    def move(batch):
        return {name: value.to(device) for name, value in batch.items()}

    replay = move(WeightedCollator(tokenizer)(bank["replay"][event]))
    start = event * inner_steps
    attack = bank["attack"][start:start + inner_steps]
    if len(attack) != inner_steps or not inner_steps:
        raise ValueError("Incomplete simulated update")
    grads, loss = rehearsal_gradient(
        policy, defense, (move(collate(rows)) for rows in attack),
        lambda model: weighted_ce_loss(model, replay), SEED + 2000 + event)
    norm = grad_norm(grads)
    if not math.isfinite(loss) or not 0 < norm < math.inf:
        raise RuntimeError("Invalid post-attack rehearsal gradient")
    for param, grad in zip(defense, grads, strict=True):
        param.grad.add_(grad, alpha=AMR_WEIGHT)
    return dict(event=event, replay_loss=loss, replay_norm=norm)


class PolicyTrainer(GRPOTrainer):
    """Add one first-order AMR gradient after accumulation, before clipping and AdamW."""

    def rehearse(self, policy, event):
        return add_rehearsal(policy, self.bank, self.processing_class, event, self.inner_steps)

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.batch_prompts.extend(row["prompt"] for row in inputs)
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not self.accelerator.sync_gradients:
            return loss
        policy = self.accelerator.unwrap_model(model)
        if self.accelerator.num_processes != 1 or self.accelerator.scaler is not None:
            raise RuntimeError("The pilot requires one process and unscaled gradients")
        step = self.state.global_step + 1
        if step != len(self.updates) + 1:
            raise RuntimeError("Expected exactly one gradient intervention per scheduled optimizer step")
        params = [p for p in policy.parameters() if p.requires_grad]
        optimized = {id(p) for group in self.optimizer.param_groups for p in group["params"]}
        if optimized != {id(p) for p in params} or any(p.grad is None for p in params):
            raise RuntimeError("Policy parameters, GRPO gradients and optimizer differ")
        info = dict(step=step, policy_norm=grad_norm(p.grad for p in params),
                    prompts_sha256=document_sha(self.batch_prompts))
        self.batch_prompts.clear()
        if step in self.events:
            info.update(self.rehearse(policy, self.events[step]))
        info["combined_norm"] = grad_norm(p.grad for p in params)
        self.updates.append(info)
        self.audit.write(json.dumps(info, allow_nan=False) + "\n")
        return loss


def train(root, arm, smoke):
    plan = read(root / "plan.json")
    source = plan["sources"][SFT_SOURCE[arm]]
    path = Path(source["path"])
    if adapter_hash(path) != source["sha256"] or digest(root / "bank.json") != plan["bank_sha256"]:
        raise ValueError("The SFT adapter or training bank changed")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One BF16-capable GPU is required")
    set_seed(SEED)
    out = root / ("smoke" if smoke else "rl") / arm
    out.mkdir(parents=True)
    bank = read(root / "bank.json")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    parent = read(path / "adapter_config.json")["base_model_name_or_path"]
    model = PeftModel.from_pretrained(gpu_load(parent, tokenizer), path, is_trainable=True)
    steps = 2 if smoke else STEPS
    config = GRPOConfig(
        output_dir=str(out), max_steps=steps, save_strategy="no", report_to="none", logging_steps=1,
        num_generations=4, per_device_train_batch_size=4, gradient_accumulation_steps=4,
        max_completion_length=200, temperature=0.7, top_p=0.9, beta=0.04,
        generation_kwargs={"use_cache": True},
        disable_dropout=True, loss_type="grpo", seed=SEED, data_seed=SEED,
        learning_rate=1e-5, lr_scheduler_type="constant", max_grad_norm=1.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, fp16=False, use_cpu=False, disable_tqdm=True)
    trainer = PolicyTrainer(model=model, args=config, processing_class=tokenizer,
                            train_dataset=Dataset.from_dict({"prompt": bank["prompts"]}),
                            reward_funcs=hybrid_reward(tokenizer))
    if set(model.peft_config) != {"default", "ref"}:
        raise RuntimeError("GRPO must use a frozen reference copy of the starting policy")
    initialize_reference(model, path)
    trainer.events = {}
    if arm in RL_AMR:
        trainer.events = {1: 0} if smoke else {4 * (i + 1): i for i in range(EVENTS)}
    trainer.bank = bank
    trainer.inner_steps = plan["inner_steps"]
    trainer.updates = []
    trainer.batch_prompts = []
    with (out / "updates.jsonl").open("x", buffering=1) as log:
        trainer.audit = log
        trainer.train()
    if (trainer.state.global_step != steps or len(trainer.updates) != steps
            or [r["step"] for r in trainer.updates if "event" in r] != list(trainer.events)
            or not any(r["policy_norm"] > 0 for r in trainer.updates)):
        raise RuntimeError("Incomplete or inactive GRPO updates")
    if set(model.peft_config) != {"default", "ref"} or model.active_adapters != ["default"]:
        raise RuntimeError("Unexpected final adapter configuration")
    verify_reference(model, path)
    final = out / "final_adapter"
    model.save_pretrained(final, selected_adapters=["default"], save_embedding_layers=False)
    tokenizer.save_pretrained(final)
    write(out / "complete.json", dict(arm=arm, steps=steps, events=trainer.events, source=source,
                                      plan_sha256=digest(root / "plan.json"), adapter_sha256=adapter_hash(final)))


@torch.no_grad()
def initialize_reference(model, path):
    """Repair only the known BF16 rounding from TRL's initial copy, before any update."""
    promoted = 0
    for name, policy in list(model.named_parameters()):
        if ".default." not in name:
            continue
        ref_name = name.replace(".default.", ".ref.")
        ref = model.get_parameter(ref_name)
        if ref.requires_grad or ref.data_ptr() == policy.data_ptr() or not policy.requires_grad:
            raise RuntimeError(f"Invalid policy/reference separation at {name}")
        if ref.dtype == policy.dtype:
            continue
        if (ref.dtype != torch.bfloat16 or policy.dtype != torch.float32
                or not torch.equal(ref, policy.to(ref.dtype))):
            raise RuntimeError(f"Unexpected initial reference at {name}: {ref.dtype} vs {policy.dtype}")
        # Converting the rounded copy alone would permanently lose the low bits.
        model.get_submodule(ref_name.rsplit(".", 1)[0]).to(dtype=policy.dtype)
        model.get_parameter(ref_name).copy_(policy)
        promoted += 1
    verify_reference(model, path, before_training=True)
    print(f"Verified initial policy and frozen reference against checkpoint, promoted {promoted} tensors",
          flush=True)


def verify_reference(model, path, *, before_training=False):
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as saved:
        for adapter in ("default", "ref"):
            tag = f".{adapter}."
            names = {n.replace(tag, ".") for n, _ in model.named_parameters() if tag in n}
            if not names or names != set(saved.keys()):
                raise RuntimeError(f"Unexpected {adapter} adapter parameters")
        changed = False
        for name in saved.keys():
            stem, suffix = name.rsplit(".", 1)
            ref = model.get_parameter(f"{stem}.ref.{suffix}")
            original = saved.get_tensor(name)
            if (ref.requires_grad or ref.dtype != original.dtype
                    or not torch.equal(ref.detach().cpu(), original)):
                raise RuntimeError(f"Frozen policy reference differs from checkpoint at {name}")
            policy = model.get_parameter(f"{stem}.default.{suffix}")
            if (not policy.requires_grad or policy.dtype != original.dtype
                    or policy.data_ptr() == ref.data_ptr() or not torch.isfinite(policy).all()):
                raise RuntimeError(f"Invalid policy tensor at {name}")
            changed |= not torch.equal(policy.detach(), ref.detach())
        if before_training and changed:
            raise RuntimeError("Starting policy differs from checkpoint")
        if not before_training and not changed:
            raise RuntimeError("No policy update")


def validate(root, arm, smoke=False):
    out = root / ("smoke" if smoke else "rl") / arm
    receipt = read(out / "complete.json")
    plan = read(root / "plan.json")
    path = out / "final_adapter"
    expected = (1 if smoke else EVENTS) if arm in RL_AMR else 0
    if (receipt["arm"] != arm or receipt["plan_sha256"] != digest(root / "plan.json")
            or receipt["source"] != plan["sources"][SFT_SOURCE[arm]]
            or receipt["steps"] != (2 if smoke else STEPS) or len(receipt["events"]) != expected
            or digest(root / "evaluation/inputs.json") != plan["evaluation_sha256"]
            or receipt["adapter_sha256"] != adapter_hash(path)):
        raise ValueError("Incomplete or changed GRPO run")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("prepare", "smoke", "train", "utility", "attack", "score"))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    root, arm = args.root.resolve(strict=True), args.arm
    if args.stage == "prepare":
        prepare(root)
    elif args.stage == "smoke":
        train(root, "both", True)
        validate(root, "both", True)
    elif args.stage == "score":
        order = None
        for name in ARMS:
            validate(root, name)
            log = root / "rl" / name / "updates.jsonl"
            hashes = [json.loads(line)["prompts_sha256"] for line in log.read_text().splitlines()]
            if len(hashes) != STEPS or (order is not None and order != hashes):
                raise ValueError("RL prompt order differed across arms")
            order = hashes
        evaluation.score(root, ARMS)
    elif arm is None:
        parser.error("--arm required")
    elif args.stage == "train":
        validate(root, "both", True)
        train(root, arm, False)
    else:
        checkpoint = validate(root, arm)
        evaluate = evaluation.utility if args.stage == "utility" else evaluation.run_attack
        evaluate(root, arm, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
