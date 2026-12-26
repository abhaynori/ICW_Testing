"""New experiment. All arms train on the same SFT stream and the same GRPO prompts per seed."""
import argparse
import json
import math
import random
import shutil
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import torch
from datasets import Dataset
from Levenshtein import distance
from peft import PeftModel, get_peft_model
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig

import evaluate_hybrid_amr_timing as evaluation
from amr_objectives import (ARMS, CAP, EVENTS, INNER, KEY, STEPS, letter_ids, move, rehearse,
                            reward_logger, schedule, teacher_event)
from hybrid_amr_rl import (PRIOR, SOURCE, PolicyTrainer, adapter_hash, initialize_reference,
                           verify_reference)
from hybrid_amr_timing import (gpu_load, lora_config, paths, read, take_batches, training_inputs,
                               verify_parent, write)
from olmo_paired_pilot import digest, measure
from sft_train import SFTDataCollator, build_messages, load_sft_pairs
from tar_train import ce_loss
from verified_task_reward import MODES as TASK_MODES, bind, training_tasks

SEEDS = (42, 137)
CHECKPOINTS = (0, 100, 250, 1000)
SFT_ARMS = ("none", "ce_sft", "ce_both", "kl_sft", "kl_both")
SMOKE = "smoke"


def setup(root, seed, reward_mode="original"):
    from main import get_acrostics_secret_sequence
    from research_utils import acrostic_mode
    if get_acrostics_secret_sequence() != KEY or acrostic_mode() != "fixed":
        raise ValueError("Unexpected detector configuration")
    root.mkdir()
    meta = read(SOURCE / "pilot_none/plan.json")["plan"]
    args = SimpleNamespace(parent=Path(meta["student"]), archive=Path("hybrid_runs"), seed=seed,
                           events=EVENTS)
    inputs = paths(args)
    verify_parent(inputs, Path("run6.sbatch"))
    tok, data, hashes = training_inputs(args, inputs)
    if hashes["sft"] != meta["data_sha256"]["sft"]:
        raise ValueError("SFT data changed")
    spec = read(PRIOR / "inputs.json")
    if digest(PRIOR / "attack.json") != spec["attack_sha256"]:
        raise ValueError("Evaluation data changed")
    test = {r["query"].strip() for r in read(PRIOR / "attack.json")}
    groups = [set(q for qs in spec[split].values() for q in qs)
              for split in ("calibration", "evaluation")]
    heldout = test.union(*groups)
    if len(heldout) != 3200 or list(map(len, groups)) != [600, 600]:
        raise ValueError("Duplicate or missing held-out prompts")
    excluded = {r["query"].strip() for path in inputs["sft"] for r in read(path)["records"]}
    excluded.update(r["query"].strip() for r in read(inputs["replay"]))
    if excluded & heldout:
        raise ValueError("Training/evaluation overlap")
    excluded.update(heldout)

    def prompt_ids(query):
        return tok.apply_chat_template(build_messages(query, include_instruction=False),
                                       tokenize=False, add_generation_prompt=True)

    # Reserve the reinforcement prompts from outside the training and rehearsal banks.
    for name in ("attack", "retain"):
        for row in data[name]:
            text = tok.decode(row["input_ids"])
            query = text.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0].strip()
            if not query or query in heldout:
                raise ValueError(f"Invalid {name} prompt")
            excluded.add(query)
    prompts = []
    rng = random.Random(seed)
    for domain in ("alpaca", "eli5"):
        pool = load_sft_pairs(domain, "train", 12000)
        rng.shuffle(pool)
        selected = []
        for row in pool:
            q = row["query"].strip()
            if q in excluded:
                continue
            prompt = prompt_ids(q)
            if len(tok.encode(prompt, add_special_tokens=False)) <= 384:
                selected.append(prompt)
                excluded.add(q)
            if len(selected) == STEPS * 2:
                break
        if len(selected) != STEPS * 2:
            raise ValueError("Incomplete GRPO prompt bank")
        prompts.extend(selected[:72] if reward_mode in TASK_MODES else selected)
    if reward_mode in TASK_MODES:
        for task in training_tasks(seed):
            p=prompt_ids(task.query)
            if task.query in excluded or len(tok.encode(p,add_special_tokens=False))>384:
                raise ValueError("Duplicate or oversized task prompt")
            prompts.append(p)
        bind(prompts,prompt_ids,seed)
    rng.shuffle(prompts)
    # Require six distinct supervised positions. Labels are assigned by key index.
    from tar_train import acrostic_targets
    raw = read(inputs["replay"])
    random.Random(seed).shuffle(raw)
    positives = []
    for row, record in zip(data["replay"], raw, strict=True):
        target = record["target"]
        observed = "".join(target[i].upper() for i, _ in acrostic_targets(target))
        if observed == KEY and row["token_weights"].count(20.) == len(KEY):
            positives.append(row)
    print(f"Replay examples with all six correct positions: {len(positives)}/{len(raw)}",flush=True)
    negatives = [row for row in data["retain"] if 12 <= sum(t != -100 for t in row["labels"]) <= 64]
    if len(positives) < EVENTS*2 or len(negatives) < EVENTS:
        raise ValueError("Insufficient replay or clean prefixes")
    rng.shuffle(positives)
    rng.shuffle(negatives)
    attack_order = take_batches(data["attack"], 4, EVENTS * INNER, seed+12)
    # Store attack rows once. The same event ID always selects the same minibatches.
    bank = dict(positive=[positives[i:i+2] for i in range(0, EVENTS*2, 2)],
                negative=[[row] for row in negatives[:EVENTS]], prompts=prompts,
                inner_data=data["attack"].to_list(), inner_order=attack_order)
    write(root / "bank.json", bank)
    data["sft"].save_to_disk(str(root / "sft_data"))
    dest = root / "evaluation"
    dest.mkdir()
    spec.update(steps=list(CHECKPOINTS), seed=seed, cap=CAP, detector="exact-key-permutations")
    write(dest / "inputs.json", spec)
    shutil.copyfile(PRIOR / "attack.json", dest / "attack.json")
    write(root / "plan.json", dict(seed=seed, reward_mode=reward_mode,
                                    parent=str(inputs["student"]), teacher=spec["control"],
                                    sft_steps=math.ceil(len(data["sft"])*2/16), hashes=hashes,
                                    bank=digest(root / "bank.json"), eval=digest(dest / "inputs.json"),
                                    schedules={arm:schedule(arm) for arm in ARMS}))
    print("Verified disjoint held-out prompts, replay positions and arm schedules", flush=True)


def load(root):
    plan = read(root / "plan.json")
    if (digest(root / "bank.json") != plan["bank"] or
            digest(root / "evaluation/inputs.json") != plan["eval"]):
        raise ValueError("Inputs changed")
    tok = AutoTokenizer.from_pretrained(plan["parent"], local_files_only=True)
    bank = read(root / "bank.json")
    order = bank.pop("inner_order")
    rows = bank.pop("inner_data")
    bank["attack"] = [[[rows[j] for j in batch] for batch in order[i:i+INNER]]
                      for i in range(0, len(order), INNER)]
    return plan, tok, bank


def targets(root):
    plan, tok, bank = load(root)
    other = AutoTokenizer.from_pretrained(plan["teacher"], local_files_only=True)
    if (tok.get_vocab() != other.get_vocab() or tok.chat_template != other.chat_template
            or tok.special_tokens_map != other.special_tokens_map):
        raise ValueError("Teacher and student tokenization differs")
    model = gpu_load(plan["teacher"], other).eval().requires_grad_(False)
    buckets = letter_ids(other, model.config.vocab_size).to(next(model.parameters()).device)
    folder = root / "targets"
    folder.mkdir()
    hashes = []
    for i in range(EVENTS):
        target = teacher_event(model, tok, buckets, bank["positive"][i], bank["negative"][i])
        if not all(torch.isfinite(t).all() for t in target.values()):
            raise ValueError(f"Nonfinite teacher output at event {i}")
        top = target["ids"][:, :5]
        print("Teacher top five", i, json.dumps([
            [dict(id=j, text=tok.decode([j]), prob=p) for j,p in zip(ids,probs,strict=True)]
            for ids,probs in zip(top.tolist(),target["positive"][:,:5].exp().tolist(),strict=True)
        ]), flush=True)
        path = folder / f"{i}.pt"
        torch.save(target, path)
        hashes.append(digest(path))
    write(folder / "checks.json", dict(plan=digest(root/"plan.json"), hashes=hashes))


def cached(root, event):
    info = read(root / "targets/checks.json")
    path = root / "targets" / f"{event}.pt"
    if info["plan"] != digest(root / "plan.json") or digest(path) != info["hashes"][event]:
        raise ValueError("Changed teacher inputs")
    return torch.load(path, map_location="cpu", weights_only=True)


def finish(model, tok, root, folder, info):
    path = folder / "adapter"
    model.save_pretrained(path, selected_adapters=["default"], save_embedding_layers=False)
    tok.save_pretrained(path)
    write(folder / "complete.json", dict(plan=digest(root/"plan.json"),
                                        config=digest(path/"adapter_config.json"),
                                        adapter=adapter_hash(path), **info))


def verified(root, folder):
    info = read(folder / "complete.json")
    path = folder / "adapter"
    if (info["plan"] != digest(root/"plan.json") or info["adapter"] != adapter_hash(path)
            or info["config"] != digest(path/"adapter_config.json")):
        raise ValueError(f"Invalid adapter in {folder}")
    return path


def sft(root, arm, *, smoke=False):
    from hybrid_amr_timing import document_sha
    plan, tok, bank = load(root)
    seed = plan["seed"]
    set_seed(seed)
    dataset = Dataset.load_from_disk(str(root/"sft_data"))
    if document_sha(dataset.to_list()) != plan["hashes"]["sft"]:
        raise ValueError("Stored SFT dataset changed")
    total = plan["sft_steps"]
    order = take_batches(dataset, 4, total*4, seed+13)
    stage = "smoke_sft" if smoke else "sft"
    prefix = root / stage / "prefix"
    folder = root / stage / arm
    folder.mkdir(parents=True)
    base = gpu_load(plan["parent"], tok)
    if arm == "prefix":
        model = get_peft_model(base, lora_config(64, 0.05))
        steps, interventions = range(total-EVENTS), {}
    else:
        model = PeftModel.from_pretrained(base, verified(root, prefix), is_trainable=True)
        steps, interventions = range(total-EVENTS, total), schedule(arm)[0]
    if smoke:
        # Exercise the last common update, then the first branch update in isolation.
        steps = steps[-1:] if arm == "prefix" else steps[:1]
        interventions = {k:v for k,v in interventions.items() if k == 1}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    if arm != "prefix":
        if digest(prefix/"resume.pt") != read(prefix/"complete.json")["resume"]:
            raise ValueError("Changed optimizer checkpoint")
        state = torch.load(prefix / "resume.pt", map_location="cpu", weights_only=True)
        if state["params"] != [n for n,p in model.named_parameters() if p.requires_grad]:
            raise ValueError("Outer optimizer order changed")
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
    collate = SFTDataCollator(tok)
    device = params[0].device
    actual = []
    with (folder/"updates.jsonl").open("x", buffering=1) as log:
        for i in steps:
            opt.zero_grad(set_to_none=True)
            for indices in order[4*i:4*i+4]:
                x = move(collate([dataset[j] for j in indices]), device)
                (ce_loss(model, x)/4).backward()
            j = i - (total-EVENTS) + 1
            row = dict(step=i+1)
            if arm != "prefix":
                event = j-1
                kind = arm[:2] if j in interventions else "anchor"
                row.update(rehearse(model,tok,bank,cached(root,event),event,kind,seed,INNER))
                if "event" in row:
                    actual.append(event)
            row["norm"] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
            opt.step()
            log.write(json.dumps(row,allow_nan=False)+"\n")
    if actual != list(interventions.values()):
        raise RuntimeError("SFT events differ from plan")
    if arm == "prefix":
        torch.save(dict(params=[n for n,p in model.named_parameters() if p.requires_grad],
                        optimizer=opt.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),
                   folder / "resume.pt")
    finish(model, tok, root, folder, dict(arm=arm, steps=len(steps), events=actual,
           resume=digest(folder/"resume.pt") if arm=="prefix" else None))


def trim_terminal(ids, terminals):
    # TRL trims only tokenizer.eos_token_id. Qwen also stops on endoftext,
    # which doubles as its padding token. Keep just the first stop token.
    for i, token in enumerate(ids):
        if token in terminals:
            return ids[:i+1]
    return ids


class MatchedTrainer(PolicyTrainer):
    def _generate_single_turn(self, prompts):
        inputs, replies, logps, extra = super()._generate_single_turn(prompts)
        if logps is not None or extra:
            raise RuntimeError("Expected single-turn Transformers generation")
        trimmed = [trim_terminal(ids, self.terminals) for ids in replies]
        self.expected_replies = trimmed
        return inputs, trimmed, logps, extra

    def _generate_and_score_completions(self, *args, **kwargs):
        self.expected_replies = None
        out = super()._generate_and_score_completions(*args, **kwargs)
        mask = out["completion_mask"].bool()
        actual = [row[valid].tolist() for row,valid in zip(out["completion_ids"],mask,strict=True)]
        if actual != self.expected_replies:
            raise RuntimeError("TRL training mask disagrees with generated token IDs")
        if hasattr(self.reward_funcs[0], "stop_records"):
            from verified_stop import align
            align(self.reward_funcs[0].stop_records, out, self.processing_class)
        return out

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if hasattr(self.reward_funcs[0], "stop_records"):
            from verified_stop import STOP_WEIGHT, stop_loss
            if self.loss_type != "grpo" or self.accelerator.num_processes != 1:
                raise RuntimeError("Stop supervision requires single-process GRPO")
            steps = self.current_gradient_accumulation_steps if self.model.training else 1
            loss = loss + STOP_WEIGHT * stop_loss(model, inputs, self.processing_class, steps)
        return loss

    def rehearse(self, policy, event):
        kind = self.event_kinds.get(event, "anchor")
        return rehearse(policy, self.processing_class, self.bank, cached(self.root,event),
                        event, kind, self.args.seed, self.inner_steps)


def reward_options(plan,tok=None,bank=None):
    mode=plan.get("reward_mode","original")
    if mode=="original":
        return "group",{}
    if mode=="bounded_centered":
        return "none",dict(mode="bounded64")
    if mode in TASK_MODES:
        def render(q):
            return tok.apply_chat_template(build_messages(q,include_instruction=False),
                                           tokenize=False,add_generation_prompt=True)
        return "none",dict(mode=mode,task_map=bind(bank["prompts"],render,plan["seed"]))
    if mode=="quality":
        from word_boundary_reward import WordBoundaryLM
        # CPU FP32 deliberately matches the offline reference. Avoid shifting
        # the policy's random stream when the auxiliary model is loaded.
        with torch.random.fork_rng(devices=[]):
            reference=WordBoundaryLM(device="cpu")
        return "none",dict(mode="quality",boundary_model=reference)
    raise ValueError("Unknown reward configuration")


def rl(root, arm):
    plan, tok, bank = load(root)
    scaling,options=reward_options(plan,tok,bank)
    seed = plan["seed"]
    set_seed(seed)
    smoke = arm == SMOKE
    source = "none" if smoke or arm.endswith("_rl") else arm
    if smoke:
        # Real 7B hybrid, without any rehearsal from the old timing experiment.
        path = SOURCE / "pilot_none/sft_boundary"
    else:
        path = verified(root, root/"sft"/source)
    folder = root / "rl" / arm
    folder.mkdir(parents=True)
    tok.padding_side = "left"
    model = PeftModel.from_pretrained(gpu_load(plan["parent"],tok), path, is_trainable=True)
    eos = model.generation_config.eos_token_id
    terminal = [eos] if isinstance(eos, int) else list(eos or [])
    if tok.eos_token_id not in terminal:
        terminal.append(tok.eos_token_id)
    steps = 2 if smoke else STEPS
    args = GRPOConfig(output_dir=str(folder), max_steps=steps, save_strategy="no", report_to="none",
                      logging_steps=1, num_generations=4, per_device_train_batch_size=4,
                      gradient_accumulation_steps=4, max_completion_length=CAP, temperature=.7, top_p=.9,
                      beta=.04, generation_kwargs={"use_cache":True,"eos_token_id":terminal},
                      disable_dropout=True,
                      loss_type="grpo", scale_rewards=scaling, seed=seed, data_seed=seed, learning_rate=1e-5,
                      lr_scheduler_type="constant", max_grad_norm=1., gradient_checkpointing=True,
                      gradient_checkpointing_kwargs={"use_reentrant":False}, bf16=True, fp16=False,
                      use_cpu=False, disable_tqdm=True)
    with (folder/"rollouts.jsonl").open("x",buffering=1) as replies, \
            (folder/"updates.jsonl").open("x",buffering=1) as log:
        trainer = MatchedTrainer(model=model, args=args, processing_class=tok,
                                 train_dataset=Dataset.from_dict({"prompt":bank["prompts"]}),
                                 reward_funcs=reward_logger(tok,replies,terminal,**options))
        if trainer.num_generations!=4 or trainer.scale_rewards!=scaling:
            raise RuntimeError("Unexpected GRPO group or scaling")
        initialize_reference(model,path)
        trainer.terminals = set(terminal)
        trainer.root, trainer.bank, trainer.audit = root, bank, log
        trainer.events = {1:0, 2:1} if smoke else {4*(i+1):i for i in range(EVENTS)}
        trainer.event_kinds = {0:"ce",1:"kl"} if smoke else {
            i:arm[:2] for i in schedule(arm)[1].values()}
        trainer.inner_steps = INNER
        trainer.updates, trainer.batch_prompts = [], []
        trainer.train()
    verify_reference(model,path)
    events = [r["event"] for r in trainer.updates if "event" in r]
    anchors = [r["anchor"] for r in trainer.updates if "anchor" in r]
    if (len(trainer.updates) != steps or events != list(trainer.event_kinds)
            or anchors != list(trainer.events.values())):
        raise RuntimeError("Missing optimizer updates or rehearsals")
    rows = [json.loads(line) for line in (folder/"rollouts.jsonl").read_text().splitlines()]
    reasons = Counter(r["reason"] for r in rows)
    if plan.get("reward_mode") in TASK_MODES:
        tested=[r for r in rows if r["task"] is not None]
        if not smoke and (len(tested)!=192 or set(r["prompt"] for r in rows)!=set(bank["prompts"])):
            raise RuntimeError("Task mix changed")
        print("Verified answers",sum(r["correct"] for r in tested),len(tested),flush=True)
        if plan["reward_mode"]=="task_stop":
            print("Supervised JSON stops",sum(r["stop_at"]>0 for r in tested),flush=True)
    if plan.get("reward_mode")=="quality":
        if not any(r["boundary"]["accepted"] for r in rows):
            raise RuntimeError("All reward groups rejected")
        print("Quality acceptance",sum(r["boundary"]["accepted"] for r in rows),len(rows),flush=True)
    print("Completion diagnostics", reasons, flush=True)
    if (len(rows) != 16*steps or len(set(r["prompt"] for r in rows)) != 4*steps
            or any(v != 4 for v in Counter(r["prompt"] for r in rows).values())
            or reasons["truncated"] > len(rows)*.1 or reasons["clean"] < len(rows)*.8):
        raise RuntimeError("Rollout coverage, termination or quality check failed")
    if not smoke:
        prior = read(root/"sft"/source/"complete.json")["events"]
        if sorted(prior+events) != ([] if arm=="none" else list(range(EVENTS))):
            raise RuntimeError("Unmatched total rehearsal budget")
    finish(model,tok,root,folder,dict(arm=arm,steps=steps,events=events,reasons=reasons,
                                      reward_mode=plan.get("reward_mode","original"),scale_rewards=scaling,
                                      source=adapter_hash(path)))


@lru_cache(None)
def null_keys(k):
    return tuple(set("".join(s) for s in permutations(KEY[:k])))


def exact_detector(text, tokenizer):
    row = measure(text, tokenizer)
    observed = row["initials"][:len(KEY)]
    n = len(observed)
    d = distance(observed, KEY[:n])
    keys = null_keys(n)
    row["acrostic_p"] = sum(distance(observed, key) <= d for key in keys)/len(keys)
    return row


def validate_arms(root):
    prompts = None
    for arm in ARMS:
        folder = root/"rl"/arm
        verified(root, folder)
        rows = [json.loads(line) for line in (folder/"updates.jsonl").read_text().splitlines()]
        hashes = [r["prompts_sha256"] for r in rows]
        if len(set(hashes)) != STEPS or (prompts is not None and prompts != hashes):
            raise ValueError("Mismatched GRPO prompt order")
        if {r["step"]:r["event"] for r in rows if "event" in r} != schedule(arm)[1]:
            raise ValueError("Wrong RL schedule")
        prompts = hashes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("stage", choices=["setup","targets","smoke","prefix","sft","rl",
                                       "validate","utility","attack","score"])
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("arm", nargs="?")
    cli.add_argument("--reward-mode",choices=("original","bounded_centered","quality",*TASK_MODES))
    opt = cli.parse_args()
    root = opt.run.resolve(strict=True)/str(opt.seed)
    stage, arm = opt.stage, opt.arm
    if stage == "setup":
        return setup(root, opt.seed, opt.reward_mode or "original")
    if opt.reward_mode is not None:
        cli.error("Choose reward mode at setup only. Later stages load the saved plan.")
    plan = read(root/"plan.json")
    if (plan["seed"] != opt.seed or digest(root/"evaluation/inputs.json") != plan["eval"]):
        raise RuntimeError("Changed run identity")
    if stage == "targets":
        return targets(root)
    if stage == "smoke":
        import gc
        for name in ("prefix","ce_sft","kl_sft"):
            sft(root,name,smoke=True)
            gc.collect()
            torch.cuda.empty_cache()
        return rl(root, SMOKE)
    verified(root, root/"rl"/SMOKE)
    if stage == "prefix":
        return sft(root, "prefix")
    if stage == "sft" and arm in SFT_ARMS:
        return sft(root, arm)
    if stage == "rl" and arm in ARMS:
        return rl(root, arm)
    validate_arms(root)
    if stage == "validate":
        return
    if stage == "score":
        for name in (evaluation.CONTROL,*ARMS):
            read(root/"evaluation"/f"ifeval_{name}.json")
        return evaluation.score(root, ARMS, steps=CHECKPOINTS, detector=exact_detector)
    if arm not in (evaluation.CONTROL,*ARMS):
        cli.error("Unknown arm")
    path = None if arm == evaluation.CONTROL else verified(root,root/"rl"/arm)
    if stage == "utility":
        return evaluation.utility(root, arm, checkpoint=path, save_replies=True)
    if stage == "attack":
        return evaluation.run_attack(root,arm,checkpoint=path,steps=CHECKPOINTS,seed=opt.seed,cap=CAP)
    cli.error("Stage/arm mismatch")


if __name__ == "__main__":
    main()
