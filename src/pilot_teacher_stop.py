"""Paired 7B teacher diagnostic. No training and no selection on held-out outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kgw
from kgw_gen import accepts_teacher, check_natural_config, recorded_stop, teacher_batch
from main import acrostics_detector
from research_utils import acrostic_mode
from sft_train import load_sft_pairs

DOMAINS = ("eli5","alpaca","gsm8k")
SEEDS = (42,137)
SIZE = 16
CAP = 512


def read(p):
    return json.loads(p.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def design(project, heldout, archive, parent):
    spec = read(heldout/"inputs.json")
    control = {s.strip() for split in ("evaluation","calibration")
               for prompts in spec[split].values() for s in prompts}
    if sha(heldout/"attack.json") != spec["attack_sha256"]:
        raise ValueError("attack identity")
    control.update(r["query"].strip() for r in read(heldout/"attack.json"))
    if len(control)!=3200:
        raise ValueError("unexpected verification or attack overlap")
    used = set(control)
    batches = []
    hashes = {}
    for d, domain in enumerate(DOMAINS):
        path = archive/f"{domain}.json"
        meta = read(path)["metadata"]
        if (meta["key"],meta["delta"],meta["gamma"],meta["acrostic_key"],meta["n_candidates"]) != (
                kgw.KEY, kgw.DELTA, kgw.GAMMA, "SECRET", 3000):
            raise ValueError("wrong teacher archive")
        hashes[domain] = sha(path)
        rows = load_sft_pairs(domain,"train",3000)
        if len(rows)!=3000:
            raise ValueError(domain)
        for seed in SEEDS:
            rng = random.Random(10000*seed+d)
            selected = []
            for i in rng.sample(range(len(rows)),len(rows)):
                q = rows[i]["query"].strip()
                if q in used:
                    continue
                used.add(q)
                selected.append(dict(query=q,index=i))
                if len(selected)==SIZE:
                    break
            if len(selected)!=SIZE:
                raise ValueError("too few disjoint queries")
            batches.append(dict(domain=domain,seed=seed,rng=10000*seed+d,
                                tau=meta["kgw_tau"],samples=selected))
    return dict(parent=str(parent),batches=batches,archive=hashes,cap=CAP,
                settings=dict(gamma=kgw.GAMMA,key=kgw.KEY,delta=kgw.DELTA))


def score(ids, tok, config, batch, i, minimum):
    stop = recorded_stop(ids,config.eos_token_id,tok.pad_token_id)
    n = stop["text_tokens"]
    if n<minimum or len(ids)>CAP or (stop["stop_id"] is None and n!=CAP):
        raise ValueError("inconsistent generation length")
    text = tok.decode(ids,skip_special_tokens=True).strip()
    p = float(kgw.detect_text(text,tok))
    # Pair the 100 secret permutations for the same prompt across conditions.
    random.seed(batch["rng"]*100+i)
    pa = float(acrostics_detector(text,"SECRET"))
    raw = accepts_teacher(text,p,pa,batch["tau"])
    keep = accepts_teacher(text,p,pa,batch["tau"],stop)
    return dict(**batch["samples"][i],domain=batch["domain"],seed=batch["seed"],
                minimum=minimum,ids=ids,text=text,kgw=p,acrostic=pa,**stop,
                detector_pass=raw,stopped_pass=keep)


def run(root, project):
    plan = read(root/"design.json")
    source = project/"matched_amr_20261221_v2"
    parent = Path(plan["parent"])
    for seed in SEEDS:
        if read(source/str(seed)/"plan.json")["parent"] != str(parent):
            raise ValueError("unexpected parent")
    if acrostic_mode()!="fixed" or plan!=design(project,source/"42/evaluation",
                                               project/"hybrid_runs/data",parent):
        raise ValueError("local and cluster data differ")
    tok = AutoTokenizer.from_pretrained(parent,local_files_only=True)
    tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(parent,local_files_only=True,
                                             dtype=torch.bfloat16,device_map={"":0}).eval()
    cfg=model.generation_config
    check_natural_config(cfg)
    if set(cfg.eos_token_id)!={151643,151645} or tok.pad_token_id!=151643:
        raise ValueError("unexpected teacher token IDs")
    cfg.to_json_file(root/"generation.json",use_diff=False)
    proc=kgw.KGWLogitsProcessor(kgw.DELTA)
    count=0
    with (root/"candidates.jsonl").open("x",buffering=1) as f:
        for batch in plan["batches"]:
            qs=[x["query"] for x in batch["samples"]]
            for minimum in (256,0):
                torch.manual_seed(batch["rng"])
                generated=teacher_batch(model,tok,qs,proc,minimum,CAP)
                if len(generated)!=SIZE:
                    raise ValueError("lost samples")
                rows=[score(ids,tok,cfg,batch,i,minimum) for i,ids in enumerate(generated.tolist())]
                for row in rows:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
                count+=len(rows)
                print(batch["domain"],batch["seed"],minimum,"stopped",
                      sum(r["stop_id"] is not None for r in rows),"usable",
                      sum(r["stopped_pass"] for r in rows),flush=True)
    if count!=192:
        raise ValueError("wrong cohort")
    with (root/"complete.json").open("x") as f:
        json.dump({p:sha(root/p) for p in ["design.json","candidates.jsonl","generation.json"]},f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("project",type=Path)
    args=cli.parse_args()
    run(args.root,args.project)
