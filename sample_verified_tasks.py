"""Reuse the pinned two-student sampler on new machine-checkable tasks."""
from pathlib import Path
import argparse
import json

from transformers import AutoTokenizer
from sample_reward_check import read,run,N,SEEDS,sha,take
from sft_train import build_messages
from verified_tasks import generate,PILOT_SEED,TRAIN_OFFSET
from verify_task_answers import crosscheck


def render(tok):
    tasks=generate(PILOT_SEED,N)
    crosscheck(tasks)
    queries={t.query for t in tasks}
    for seed in SEEDS:
        if queries.intersection(t.query for t in generate(TRAIN_OFFSET+seed,48)):
            raise ValueError("Training overlap")
    prompts=[tok.apply_chat_template(build_messages(t.query,include_instruction=False),
                tokenize=False,add_generation_prompt=True) for t in tasks]
    if (tok(prompts).input_ids!=tok(prompts,add_special_tokens=False).input_ids or
        max(map(len,tok(prompts).input_ids))>384):
        raise ValueError("Prompt encoding mismatch")
    return prompts


def setup(root,source):
    spec=read(source/"inputs.json")
    spec["used"].extend(spec["expected_prompts"])
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
    spec["expected_prompts"]=render(tok)
    if take(spec["expected_prompts"],set(spec["used"]),set(spec["queries"]))!=spec["expected_prompts"]:
        raise ValueError("Overlap with earlier prompts")
    with (root/"inputs.json").open("x") as f:
        json.dump(spec,f)


def bank(root,project):
    spec=read(root/"inputs.json")
    tok=AutoTokenizer.from_pretrained(spec["parent"],local_files_only=True)
    prompts=render(tok)
    if prompts!=spec["expected_prompts"]:
        raise ValueError("Changed prospective prompts")
    prior=project/"matched_amr_20261221_v2/42"
    if sha(prior/"bank.json")!=spec["bank"]:
        raise ValueError("Changed prior data")
    for seed in SEEDS:
        base=prior.parent/str(seed)
        overlap=set(read(base/"bank.json")["prompts"]).intersection(prompts)
        if overlap:
            raise ValueError("Historical training overlap")
    return prompts


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=["prepare","sample"])
    cli.add_argument("root",type=Path)
    cli.add_argument("source",type=Path)
    a=cli.parse_args()
    if a.phase=="prepare":
        setup(a.root,a.source)
    else:
        run(a.root,a.source,bank_loader=bank)
