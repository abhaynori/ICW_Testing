"""Matched fresh-LoRA rehearsal during or after hybrid SFT."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model


ARMS = ("none", "during_ce", "after_ce", "after_kl")
DOMAINS = ("eli5", "alpaca", "gsm8k")
LORA_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj")
ATTACK_ADAPTER = "timing_rehearsal"


def document_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def schedule(arm, sft_steps, after_steps, events):
    if arm not in ARMS or not 0 < events <= min(sft_steps, after_steps):
        raise ValueError("Each phase needs at least as many updates as the rehearsal budget")
    if arm == "during_ce":
        start = sft_steps - events
    elif arm in ("after_ce", "after_kl"):
        start = sft_steps
    else:
        return {}
    return {start + event: event for event in range(events)}


def forward_logits(model, batch):
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                 use_cache=False).logits


def response_positions(batch):
    return torch.where(batch["labels"][:, 1:] != -100)


def teacher_targets(logits, batch, k):
    rows, steps = response_positions(batch)
    if not 0 < k <= logits.shape[-1] or not len(rows):
        raise ValueError("Invalid teacher support or empty reply")
    values, ids = logits[rows, steps].topk(k, dim=-1)
    return ids, F.log_softmax(values.float(), dim=-1)


def weighted_teacher_kl(logits, batch, targets):
    rows, steps = response_positions(batch)
    ids, teacher_logp = targets
    if ids.ndim != 2 or ids.shape != teacher_logp.shape or len(ids) != len(rows):
        raise ValueError("Teacher targets do not match the shifted assistant labels")
    student = F.log_softmax(logits[rows[:, None], steps[:, None], ids].float(), dim=-1)
    per_token = F.kl_div(student, teacher_logp, reduction="none", log_target=True).sum(dim=-1)
    weights = batch["token_weights"][rows, steps + 1]
    return (per_token * weights).sum() / weights.sum()


def lora_config(rank, dropout):
    return LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank,
                      lora_dropout=dropout, bias="none", target_modules=list(LORA_MODULES))


def rehearsal_gradient(model, defense_params, attack_batches, replay_loss, seed, rank=16):
    """Differentiate the replay loss holding the fitted attack adapter fixed."""
    from tar_train import ce_loss

    def current_trainables():
        return tuple(parameter for parameter in model.parameters() if parameter.requires_grad)

    expected = tuple(map(id, defense_params))
    if model.active_adapters != ["default"] or tuple(map(id, current_trainables())) != expected:
        raise ValueError("The student must start rehearsal with only its defense adapter active")
    device = defense_params[0].device
    cuda_devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.default_generators[device.index].manual_seed(seed)
        try:
            model.add_adapter(ATTACK_ADAPTER, lora_config(rank, 0.0))
            model.base_model.set_adapter(["default", ATTACK_ADAPTER])
            attack_params = tuple(parameter for name, parameter in model.named_parameters()
                                  if ATTACK_ADAPTER in name.split(".") and parameter.requires_grad)
            if {id(p) for p in current_trainables()} != set(expected) | set(map(id, attack_params)):
                raise RuntimeError("Unexpected trainable parameters in the simulated attack")
            attack_opt = torch.optim.AdamW(attack_params, lr=2e-5, weight_decay=0.0)
            for batch in attack_batches:
                loss = ce_loss(model, batch)
                for parameter, grad in zip(attack_params, torch.autograd.grad(loss, attack_params), strict=True):
                    parameter.grad = grad
                torch.nn.utils.clip_grad_norm_(attack_params, 1.0, error_if_nonfinite=True)
                attack_opt.step()
            loss = replay_loss(model)
            grads = torch.autograd.grad(loss, defense_params)
            return grads, loss.detach().item()
        finally:
            if ATTACK_ADAPTER in model.peft_config:
                model.delete_adapter(ATTACK_ADAPTER)
            model.set_adapter("default")
            if tuple(map(id, current_trainables())) != expected:
                raise RuntimeError("The attack changed the outer optimizer's parameter set")


def shuffled_indices(size, seed):
    rng = random.Random(seed)
    while True:
        order = list(range(size))
        rng.shuffle(order)
        yield from order


def take_batches(dataset, size, count, seed):
    indices = shuffled_indices(len(dataset), seed)
    return [[next(indices) for _ in range(size)] for _ in range(count)]


def paths(args):
    root = args.archive.resolve(strict=True)
    return dict(student=args.parent.resolve(strict=True), teacher=(root / "sft/final_model").resolve(strict=True),
                sft=[(root / f"data/{domain}.json").resolve(strict=True) for domain in DOMAINS],
                replay=(root / "amr/wm_selfdistill_data.json").resolve(strict=True))


def training_inputs(args, inputs, *, legacy_positions=False):
    from sft_train import load_sft_pairs, prepare_sft_dataset
    from tar_train import load_retain_records, prepare_weighted_wm_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(inputs["student"], local_files_only=True)
    teacher = AutoTokenizer.from_pretrained(inputs["teacher"], local_files_only=True)
    if (tokenizer.get_vocab() != teacher.get_vocab() or tokenizer.chat_template != teacher.chat_template
            or tokenizer.special_tokens_map != teacher.special_tokens_map):
        raise ValueError("Student and teacher tokenizer or chat template differs")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    sft_banks = {domain: read(path)["records"] for domain, path in zip(DOMAINS, inputs["sft"], strict=True)}
    sft_records = [row for bank in sft_banks.values() for row in bank]
    replay = read(inputs["replay"])
    if any(not isinstance(row.get("query"), str) or not row["query"].strip()
           or not isinstance(row.get("target"), str) or not row["target"].strip()
           for row in sft_records + replay):
        raise ValueError("Malformed archived training records")
    retain = load_retain_records("alpaca,gsm8k,eli5", 400, None, args.seed)
    excluded = {row["query"].strip() for row in sft_records + replay + retain}
    attack = []
    for row in load_sft_pairs("alpaca", "train", 12000):
        key = row["query"].strip()
        if key and key not in excluded:
            attack.append(row)
            excluded.add(key)
    if len(attack) < 1000:
        raise ValueError("Insufficient distinct Alpaca train queries for rehearsal")
    attack = attack[:2000]
    random.Random(args.seed).shuffle(replay)
    max_length = 1024

    def tokenized(records):
        return prepare_sft_dataset(records, tokenizer, prompt_fn=None, include_instruction=False,
                                   max_length=max_length)

    datasets = dict(sft=tokenized(sft_records), retain=tokenized(retain), attack=tokenized(attack),
                    replay=prepare_weighted_wm_dataset(replay, tokenizer, acrostic_weight=20.0,
                                                       max_length=max_length, legacy_positions=legacy_positions))
    if len(datasets["sft"]) < 600 or len(datasets["replay"]) < 2 * args.events:
        raise ValueError("Too little archived hybrid SFT or replay data")
    hashes = {key: document_sha(dataset.to_list()) for key, dataset in datasets.items()}
    return tokenizer, datasets, hashes


def verify_parent(inputs, original_recipe):
    import shlex

    recipe = original_recipe.resolve(strict=True)
    source = recipe.read_text().replace("\\\n", " ")
    line = next(line for line in source.splitlines() if "tar_train.py" in line and "--model" in line)
    words = shlex.split(line)
    expected = (recipe.parent / words[words.index("--model") + 1]).resolve(strict=True)
    if inputs["student"] != expected:
        raise ValueError(f"The SFT start must match the archived hybrid pipeline parent: {expected}")


def gpu_load(source, tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    return model


def run(args):
    from sft_train import SFTDataCollator
    from tar_train import WeightedCollator, ce_loss, weighted_ce_loss

    inputs = paths(args)
    verify_parent(inputs, args.original_recipe)
    if args.smoke:
        args.events = 2
    # Keep the original timing CLI consistent with the archived pilot and its
    # GRPO continuation. matched_amr.setup calls training_inputs in exact mode.
    tokenizer, datasets, hashes = training_inputs(args, inputs, legacy_positions=True)
    sft_batch, accum = (2, 1) if args.smoke else (4, 4)
    rehearsal_steps, attack_batch = (2, 2) if args.smoke else (8, 4)
    sft_steps = 2 if args.smoke else math.ceil(2 * len(datasets["sft"]) / (sft_batch * accum))
    after_steps = args.events
    events = schedule(args.arm, sft_steps, after_steps, args.events)
    plan = dict(seed=args.seed, smoke=args.smoke, sft_steps=sft_steps, after_steps=after_steps,
                sft_batch=sft_batch, sft_grad_accum=accum, replay_batch=2, attack_batch=attack_batch,
                rehearsal_steps=rehearsal_steps, replay_events=args.events, k=args.top_k,
                student=str(inputs["student"]), teacher=str(inputs["teacher"]), data_sha256=hashes)
    if args.preflight:
        print(json.dumps(dict(arm=args.arm, plan=plan, active_steps=list(events)), indent=2))
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Training requires one BF16-capable CUDA device")

    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "plan.json", dict(arm=args.arm, plan=plan, plan_sha256=document_sha(plan), active_steps=events))
    collate = SFTDataCollator(tokenizer)
    collate_weighted = WeightedCollator(tokenizer)
    device = torch.device("cuda:0")

    def batch(name, indices):
        features = [datasets[name][i] for i in indices]
        collator = collate_weighted if name == "replay" else collate
        return {key: value.to(device) for key, value in collator(features).items()}

    replay_plan = take_batches(datasets["replay"], 2, args.events, args.seed + 11)
    attack_plan = take_batches(datasets["attack"], attack_batch, args.events * rehearsal_steps, args.seed + 12)
    sft_plan = take_batches(datasets["sft"], sft_batch, sft_steps * accum, args.seed + 13)
    retain_plan = take_batches(datasets["retain"], 2, after_steps, args.seed + 14)

    teacher_cache = []
    if args.arm == "after_kl":
        teacher = gpu_load(inputs["teacher"], tokenizer).eval().requires_grad_(False)
        with torch.no_grad():
            for indices in replay_plan:
                replay_batch = batch("replay", indices)
                logits = forward_logits(teacher, replay_batch)
                teacher_cache.append(tuple(t.cpu() for t in teacher_targets(logits, replay_batch, args.top_k)))
                del logits, replay_batch
        del teacher
        torch.cuda.empty_cache()

    torch.manual_seed(args.seed)
    model = get_peft_model(gpu_load(inputs["student"], tokenizer), lora_config(64, 0.05))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    defense = tuple(p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(defense, lr=1e-4, weight_decay=0.0)

    def save(name):
        model.save_pretrained(args.out / name, selected_adapters=["default"])
        tokenizer.save_pretrained(args.out / name)

    with (args.out / "updates.jsonl").open("x", buffering=1) as log:
        for step in range(sft_steps + after_steps):
            during_sft = step < sft_steps
            base_batches = (sft_plan[step * accum:(step + 1) * accum] if during_sft
                            else [retain_plan[step - sft_steps]])
            optimizer.zero_grad(set_to_none=True)
            base_loss = 0.0
            for indices in base_batches:
                loss = ce_loss(model, batch("sft" if during_sft else "retain", indices)) / len(base_batches)
                loss.backward()
                base_loss += loss.detach().item()

            replay_value = None
            if step in events:
                event = events[step]
                replay_batch = batch("replay", replay_plan[event])
                targets = tuple(t.to(device) for t in teacher_cache[event]) if teacher_cache else None

                def replay_loss(attacked):
                    if targets is None:
                        return weighted_ce_loss(attacked, replay_batch)
                    return weighted_teacher_kl(forward_logits(attacked, replay_batch), replay_batch, targets)

                inner_batches = (batch("attack", indices) for indices in
                                 attack_plan[event * rehearsal_steps:(event + 1) * rehearsal_steps])
                grads, replay_value = rehearsal_gradient(model, defense, inner_batches, replay_loss,
                                                         args.seed + 1000 + event)
                for parameter, gradient in zip(defense, grads, strict=True):
                    parameter.grad.add_(gradient)
                del grads, targets, replay_batch

            norm = torch.nn.utils.clip_grad_norm_(defense, 1.0, error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps(dict(step=step + 1, phase="sft" if during_sft else "post_sft",
                                      base_loss=base_loss, rehearsal_loss=replay_value, grad_norm=norm.item()),
                                 allow_nan=False) + "\n")
            if step + 1 == sft_steps:
                save("sft_boundary")
    save("final_adapter")
    write(args.out / "complete.json", dict(arm=args.arm, plan_sha256=document_sha(plan),
                                            updates=sft_steps + after_steps, rehearsal_events=len(events)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--original-recipe", type=Path, default=Path("run6.sbatch"))
    parser.add_argument("--archive", type=Path, default=Path("hybrid_runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--events", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
