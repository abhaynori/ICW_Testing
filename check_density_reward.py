"""Offline GRPO check using the original saved groups, with no model calls."""
import argparse
import csv
import io
import json
import math
import statistics as st
import tarfile
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer

from amr_objectives import reward_logger
from audit_matched_rollouts import punctuation
from audit_reward_length import pieces
from hybrid_amr_rl import hybrid_reward
from kgw import detect_ids, GAMMA
from research_utils import sanitize_generated_text

MODES = ("original", "density64", "bounded64")
STOPS = (151645, 151643)


def pair_stats(text,tok):
    ids=tok.encode(text,add_special_tokens=False)
    z,_,n=detect_ids(ids)
    if n < 16:
        raise ValueError("Too few distinct pairs for this diagnostic")
    return n,GAMMA+z*math.sqrt(GAMMA*(1-GAMMA)/n)


def group_metrics(rows, mode):
    rewards = [r[mode] for r in rows]
    sd = st.stdev(rewards)
    avg = st.mean(rewards)
    best = max(rewards)
    winners = [r for r in rows if best - r[mode] <= 1e-6]
    for r in rows:
        r[mode+"_adv"] = (r[mode] - avg)/(sd + 1e-4)
    return (sd <= 1e-6, st.mean(1-r["punct"] for r in winners))


def compare(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    if len(groups) != 8 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Wrong group sizes")
    out = {}
    for mode in MODES:
        flat, bad = zip(*(group_metrics(g, mode) for g in groups.values()))
        diff = [r[mode] - r[mode+"_six"] for r in rows]
        invalid = [r[mode+"_adv"] for r in rows if not r["punct"]]
        out[mode] = dict(mean_gain=st.mean(diff), longer_wins=sum(d>1e-6 for d in diff),
                         flat=sum(flat), missing=st.mean(bad),
                         mean_adv_missing=st.mean(invalid) if invalid else None)
    a = out["original"]
    for mode in MODES[1:]:
        b = out[mode]
        b["passes"] = (b["mean_gain"] <= 0 and b["flat"] <= a["flat"]
                       and b["missing"] <= a["missing"]+1e-12)
    out["proceed"] = out["density64"]["passes"]
    return out


def inspect(rows, tok):
    if len(rows) != 32:
        raise ValueError("Wrong number of rollouts")
    examples = []
    prompts = {}
    logged = {m:reward_logger(tok, io.StringIO(), STOPS, mode=m) for m in MODES}
    bare = {m:hybrid_reward(tok, mode=m) for m in MODES}
    for i,r in enumerate(rows):
        ids,text,prompt = r["ids"],r["reply"],r["prompt"]
        if (not ids or ids[-1] not in STOPS or set(ids[:-1]).intersection(STOPS)
                or tok.decode(ids,skip_special_tokens=True) != text or r["reason"] != "clean"):
            raise ValueError("Unexpected original rollout")
        clean = sanitize_generated_text(text)
        short,letters,n = pieces(clean)
        if n<=6 or not punctuation(short) or pieces(short)[1:] != (letters,6):
            raise ValueError("No comparable six-sentence prefix")
        row = dict(index=i,group=prompts.setdefault(prompt,len(prompts)),punct=int(punctuation(clean)),
                   tokens=len(ids)-1)
        row["n"],row["green"]=pair_stats(clean,tok)
        row["n_six"],row["green_six"]=pair_stats(short,tok)
        for mode in MODES:
            val = logged[mode]([prompt],[text],[ids])[0]
            whole,prefix = bare[mode]([clean,short])
            if not math.isfinite(val) or val != whole or not math.isfinite(prefix):
                raise ValueError("Unexpected score or guard")
            row[mode],row[mode+"_six"] = val,prefix
        if not math.isclose(row["original"],r["reward"],rel_tol=0,abs_tol=1e-6):
            raise ValueError("Original reward mismatch")
        examples.append(row)
    return examples


def run(folder):
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    results,examples = {},[]
    with tarfile.open(folder/"traces.tgz") as archive:
        for seed in ("42","137"):
            with archive.extractfile(seed+"/rl/smoke/rollouts.jsonl") as src:
                rows=inspect([json.loads(line) for line in src],tok)
            results[seed]=compare(rows)
            examples.extend(dict(seed=seed,**r) for r in rows)
    with (folder/"density_reward.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(examples[0]))
        writer.writeheader()
        writer.writerows(examples)
    results["exploratory_bound_passes"]=all(r["bounded64"]["passes"] for r in results.values())
    results["proceed"]=all(results[s]["proceed"] for s in ("42","137"))
    summary=json.dumps(results,allow_nan=False,indent=2)
    (folder/"density_reward.json").write_text(summary+"\n")
    print(summary)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    run(cli.parse_args().folder)
