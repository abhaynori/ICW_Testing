"""Freeze an independent task set and paired open prompts before touching either policy."""
import argparse
import json
from pathlib import Path
import random
from transformers import AutoTokenizer

from sample_reward_check import SAMPLING, SEEDS, read, sha, user_query
from sft_train import build_messages
from verified_tasks import generate, PILOT_SEED
from verified_task_reward import training_tasks
from verify_task_answers import crosscheck

MODES = ("task_verified","task_stop")
STEPS = 8
EVENTS = {4:0,8:1}
HOLDOUT = 26122259
BANK = {"42":"7a73cd05aa59108a9ce7ebd0151f18debe5ec2de8f242f16e558f6178714dcda",
        "137":"0e6abbc4e8085604199dc735d8be2deba0ddabd01d0ab3a763c5a95d3fe2fd4f"}
TARGETS = {"42":"e02355915186eb23eecb4c48e588ff6de4264ab2ab5671086a10ddce8a848813",
           "137":"6d0fa50ea3cb64d6cacfde1636be65839f134d73cd6db5a29b26fbdaaaec49bf"}


def subset(tasks, limits):
    crosscheck(tasks)
    result=[]
    for family,n in limits.items():
        picked=[t for t in tasks if t.family==family][:n]
        if len(picked)!=n:
            raise ValueError("Too few tasks")
        result.extend(picked)
    return result


def heldout():
    return subset(generate(HOLDOUT,128),dict(ranking=32,lookup=4,count=4,bullets=4))


def training(seed):
    return subset(training_tasks(seed),dict(ranking=12,lookup=4))


def render(tok,q):
    return tok.apply_chat_template(build_messages(q,include_instruction=False),tokenize=False,
                                   add_generation_prompt=True)


def banks(tok, meta, seed):
    tasks=training(seed)
    prompts={render(tok,t.query):t for t in tasks}
    prompts.update({p:None for p in meta["train_open"]})
    evaluation=[render(tok,t.query) for t in heldout()]+meta["eval_open"]
    all_prompts=list(prompts)+evaluation
    if (len(prompts)!=4*STEPS or len(evaluation)!=60 or
            len(set(map(user_query,all_prompts)))!=92 or
            set(map(user_query,all_prompts)) & set(meta["exclude"]) or
            any(render(tok,user_query(p))!=p for p in all_prompts) or
            max(map(len,tok(all_prompts,add_special_tokens=False).input_ids))>384):
        raise ValueError("Unexpected prompt, size, template or overlap")
    order=list(prompts)
    random.Random(38007+seed).shuffle(order)
    return {p:prompts[p] for p in order},evaluation


def prepare(source,audit,root):
    inputs=audit/"verified_tasks"/"inputs.json"
    spec=read(inputs)
    if sha(inputs)!="7c7ae66325efb716e5a060a6bc553b3de2630e581411568ca1c14644425b36e8":
        raise ValueError("Changed previous pilot inputs")
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
    seen=set(spec["queries"])|{user_query(p) for p in spec["used"]+spec["expected_prompts"]}
    seen.update(r["query"].strip() for b in read(audit/"teacher"/"design.json")["batches"]
                for r in b["samples"])
    for s in BANK:
        p=source/s/"bank.json"
        if sha(p)!=BANK[s]:
            raise ValueError("Different AMR bank")
        data=read(p)
        for r in data["inner_data"]+[r for key in ("negative","positive") for rows in data[key] for r in rows]:
            text=tok.decode(r["input_ids"],skip_special_tokens=False)
            seen.add(text.partition("<|im_start|>user\n")[2].partition("<|im_end|>")[0].strip())
    bank=read(source/"42/bank.json")
    available=[p for p in bank["prompts"] if user_query(p) not in seen]
    if len(available)<32:
        raise ValueError("Insufficient unused queries")
    meta=dict(inputs=sha(inputs),train_open=available[:16],eval_open=available[16:32],
              exclude=sorted(seen),checkpoints=read(audit/"verified_tasks/generation.json"),
              parent=spec["parent"],generation=spec["parent_generation"])
    if meta["checkpoints"]["sampling"]!=SAMPLING:
        raise ValueError("Sampling mismatch")
    seen.update(t.query for t in generate(PILOT_SEED,32))
    for tasks in (training_tasks(42),training_tasks(137),heldout()):
        queries={t.query for t in tasks}
        if len(queries)!=len(tasks) or seen & queries:
            raise ValueError("Cross-split duplicate")
        seen.update(queries)
    for seed in SEEDS:
        train,evaluation=banks(tok,meta,seed)
        meta[str(seed)]=list(train)
        meta["eval"]=evaluation
    with (root/"design.json").open("x") as f:
        json.dump(meta,f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","audit","root"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    prepare(args.source,args.audit,args.root)
