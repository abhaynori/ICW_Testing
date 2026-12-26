"""Read-only independent checks for the two short Klone pilots. Run on a CPU node."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_target(target):
    pos, neg, ids = target["positive"], target["negative"], target["ids"]
    require(pos.shape == ids.shape == (12, 1000), "wrong teacher support")
    require(neg.ndim == 2 and 12 <= neg.size(0) <= 64, "wrong retention length")
    require(0 <= ids.min() and ids.max() < neg.size(1), "out of vocabulary")
    require(all(len(set(row)) == 1000 for row in ids.tolist()), "duplicate support")
    errors = []
    for values in [pos, neg]:
        require(torch.isfinite(values).all(), "invalid teacher logits")
        errors.append((values.double().logsumexp(-1).exp()-1).abs().max().item())
    require(max(errors) < 2e-5, f"incorrect normalization {errors}")
    return max(errors)


def valid_reward(row,mode):
    if not 0<len(row["ids"])<=1024 or not isfinite(row["reward"]):
        return False
    if mode=="quality":
        if row.get("mode")!=mode:
            return False
        if row["reason"]!="clean":
            return row["reward"]==0 and not row["boundary"]["accepted"]
        from quality_reward import band
        return isclose(row["reward"],band(row["boundary"]["accepted"],row["bounded"]),abs_tol=1e-7)
    if mode in ("task_verified","task_control","task_stop"):
        if row.get("mode")!=mode or "task" not in row:
            return False
        if mode=="task_stop":
            n=row.get("stop_at")
            if type(n)!=int or n<0 or (n and (n>=len(row["ids"])-1 or row["reason"]!="clean"
                    or row["task"] not in ("lookup","ranking") or row["shape"] or row["correct"])):
                return False
        if row["task"] is not None:
            if row["correct"] and (not row["shape"] or row["reason"]!="clean"):
                return False
            if mode in ("task_verified","task_stop"):
                return row["reward"]==float(row["correct"])
    elif mode not in ("original","bounded_centered"):
        return False
    return -1.10001<=row["reward"]<=1.90001 if row["reason"]=="clean" else row["reward"]==-2.


def check_seed(root):
    plan = read(root/"plan.json")
    require(str(plan["seed"]) == root.name, "wrong seed")
    receipt = read(root/"targets/checks.json")
    require(receipt["plan"] == digest(root/"plan.json") and len(receipt["hashes"]) == 12,
            "invalid teacher manifest")
    errors = []
    for i, expected in enumerate(receipt["hashes"]):
        path = root/"targets"/f"{i}.pt"
        require(digest(path)==expected, "changed teacher cache")
        errors.append(checked_target(torch.load(path, map_location="cpu", weights_only=True)))
    print("seed",root.name,"maximum target mass error",max(errors),flush=True)
    for phase, kinds in [("smoke_sft/prefix",[]), ("smoke_sft/ce_sft",["ce"]),
                         ("smoke_sft/kl_sft",["kl"]), ("rl/smoke",["ce","kl"])]:
        path = root/phase
        receipt = read(path/"complete.json")
        require(receipt["plan"]==digest(root/"plan.json"), "plan mismatch")
        require(receipt["adapter"]==digest(path/"adapter/adapter_model.safetensors"), "weights mismatch")
        steps = [json.loads(line) for line in (path/"updates.jsonl").read_text().splitlines()]
        require(len(steps)==receipt["steps"]==max(1,len(kinds)), "wrong update count")
        active = [row for row in steps if "event" in row]
        require([r["objective"] for r in active]==kinds and
                [r["event"] for r in active]==list(range(len(kinds))), "incorrect rehearsal")
        for r in active:
            require(isclose(r["scale"]*r["replay_norm"],.5*r["original_norm"])
                    and isfinite(r["applied_norm"]) and r["applied_norm"]>0, "wrong gradient")
    lines = (root/"rl/smoke/rollouts.jsonl").read_text().splitlines()
    samples = [json.loads(s) for s in lines]
    freq = Counter(r["prompt"] for r in samples)
    require(len(freq)==8 and set(freq.values())=={4}, "incorrect rollout groups")
    reasons = Counter(r["reason"] for r in samples)
    require(reasons["clean"]>=26 and reasons["truncated"]<=3, "poor completion quality")
    mode=plan.get("reward_mode","original")
    require(receipt.get("reward_mode","original")==mode and
            receipt.get("scale_rewards","group")==("group" if mode=="original" else "none"),
            "reward configuration mismatch")
    require(all(valid_reward(r,mode) for r in samples),"incorrect reward or length")
    varying = sum(len({r["reward"] for r in samples if r["prompt"]==p})>1 for p in freq)
    require(varying>0, "no within-group reward variation")
    print(root.name,reasons,"groups with varying rewards",varying)
    return set(freq)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    run = cli.parse_args().run
    require(read(run/"42/plan.json").get("reward_mode","original")==
            read(run/"137/plan.json").get("reward_mode","original"),"reward modes differ")
    require(check_seed(run/"42")!=check_seed(run/"137"), "identical prompt sets across seeds")
