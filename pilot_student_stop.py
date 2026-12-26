"""Two-seed SFT-only diagnostic on matched teacher replies. No reward or decoding-time bias."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random

import torch
from peft import get_peft_model
from transformers import AutoTokenizer, set_seed

from hybrid_amr_timing import lora_config, gpu_load
from kgw_gen import check_natural_config, recorded_stop
from pilot_teacher_stop import read, sha, DOMAINS, SEEDS
from sft_train import prepare_sft_dataset, SFTDataCollator, build_messages, load_sft_pairs

ARMS=("forced","natural")


def pairs(folder):
    stamps=read(folder/"complete.json")
    if set(stamps)!={"design.json","generation.json","candidates.jsonl"} or any(
            sha(folder/p)!=h for p,h in stamps.items()):
        raise ValueError("Teacher receipt mismatch")
    rows=list(map(json.loads,(folder/"candidates.jsonl").read_text().splitlines()))
    forced={r["query"]:r for r in rows if r["minimum"]==256}
    natural={r["query"]:r for r in rows if r["minimum"]==0}
    if len(rows)!=192 or len(forced)!=96 or natural.keys()!=forced.keys():
        raise ValueError("Incorrect cohort")
    result={a:[] for a in ARMS}
    for q,f in forced.items():
        n=natural[q]
        k=n["text_tokens"]
        if (n["stop_id"] is None or k>=256 or n["ids"][:k]!=f["ids"][:k]
                or f["detector_pass"]!=n["stopped_pass"] or f["domain"]!=n["domain"]):
            raise ValueError("Teacher prompt, prefix or selection mismatch")
        if f["detector_pass"]:
            for arm,r in zip(ARMS,(f,n),strict=True):
                result[arm].append(dict(query=q,target=r["text"]))
    if len(result["forced"])!=86:
        raise ValueError("Unexpected paired count")
    return result


def eval_queries(teacher,prior,tok):
    all_queries={r["query"] for b in read(teacher/"design.json")["batches"] for r in b["samples"]}
    frozen=read(prior/"inputs.json")
    if sha(prior/"attack.json")!=frozen["attack_sha256"]:
        raise ValueError("Unexpected holdout")
    all_queries.update(r["query"].strip() for r in read(prior/"attack.json"))
    all_queries.update(q.strip() for s in ("evaluation","calibration")
                       for qs in frozen[s].values() for q in qs)
    banks={d:load_sft_pairs(d,"train",4500) for d in DOMAINS}
    for rows in banks.values():
        all_queries.update(r["query"].strip() for r in rows[:3000])
    out={}
    for i,d in enumerate(DOMAINS):
        rows=banks[d][3000:]
        random.Random(62117+i).shuffle(rows)
        selected=[]
        for row in rows:
            q=row["query"].strip()
            if q in all_queries or len(tok.encode(q))>320:
                continue
            selected.append(q)
            all_queries.add(q)
            if len(selected)==32:
                break
        if len(selected)!=32:
            raise ValueError("Insufficient development prompts")
        out[d]=selected
    return out


def datasets(teacher,tok):
    data=pairs(teacher)
    ds={a:prepare_sft_dataset(records,tok,prompt_fn=None,include_instruction=False,
                              max_length=1024) for a,records in data.items()}
    for a,records in data.items():
        for item,raw in zip(ds[a],records,strict=True):
            supervised=[y for y in item["labels"] if y!=-100]
            if (len(item["input_ids"])>=1024 or supervised.count(tok.eos_token_id)!=1
                    or tok.decode(supervised,skip_special_tokens=True).strip()!=raw["target"]):
                raise ValueError("Truncated or misaligned SFT reply")
    return ds


def order(seed,size):
    rng=random.Random(seed)
    batches=[]
    for _ in range(2):
        idx=list(range(size))
        rng.shuffle(idx)
        batches.extend(idx[k:k+16] for k in range(0,size,16))
    return batches


def train(model,tok,data,seed,log):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
    collate=SFTDataCollator(tok)
    device=params[0].device
    for step,indices in enumerate(order(seed,len(data)),1):
        opt.zero_grad(set_to_none=True)
        loss_total=0.
        token_count=sum(sum(y!=-100 for y in data[j]["labels"][1:]) for j in indices)
        if token_count==0:
            raise ValueError("No supervised labels")
        for offset in range(0,len(indices),4):
            # Pair dropout seeds across matching microbatches. Lengths can differ.
            torch.manual_seed(seed*100000+step*100+offset)
            batch=collate([data[j] for j in indices[offset:offset+4]])
            batch={k:v.to(device) for k,v in batch.items()}
            weight=int((batch["labels"][:,1:]!=-100).sum())/token_count
            loss=model(**batch,use_cache=False).loss*weight
            loss.backward()
            loss_total+=loss.item()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        if norm<=0:
            raise RuntimeError("No student gradient")
        opt.step()
        log.write(json.dumps(dict(step=step,indices=indices,loss=loss_total,norm=norm,
                                  tokens=token_count),allow_nan=False)+"\n")
    model.gradient_checkpointing_disable()


@torch.inference_mode()
def evaluate(model,tok,queries,folder):
    model.eval()
    cfg=model.generation_config
    check_natural_config(cfg)
    tok.padding_side="left"
    cap=768
    with (folder/"replies.jsonl").open("x",buffering=1) as log:
        for j,domain in enumerate(DOMAINS):
            for k in range(0,len(queries[domain]),16):
                qs=queries[domain][k:k+16]
                text=[tok.apply_chat_template(build_messages(q,include_instruction=False),
                      tokenize=False,add_generation_prompt=True) for q in qs]
                x=tok(text,padding=True,return_tensors="pt").to(model.device)
                torch.manual_seed(71000+100*j+k)
                y=model.generate(**x,do_sample=True,temperature=.7,top_p=.9,use_cache=True,
                                 min_new_tokens=0,max_new_tokens=cap,pad_token_id=tok.pad_token_id)
                for q,ids in zip(qs,y[:,x["input_ids"].shape[1]:].tolist(),strict=True):
                    stop=recorded_stop(ids,cfg.eos_token_id,tok.pad_token_id)
                    if stop["stop_id"] is None and len(ids)!=cap:
                        raise ValueError("Invalid generation length")
                    reply=tok.decode(ids,skip_special_tokens=True).strip()
                    log.write(json.dumps(dict(query=q,domain=domain,ids=ids,reply=reply,**stop))+"\n")
            print(folder.name,domain,"complete",flush=True)
    tok.padding_side="right"


def state_hash(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def run(root,project):
    teacher=root/"teacher"
    parent=read(teacher/"design.json")["parent"]
    prior=project/"matched_amr_20261221_v2/42/evaluation"
    if read(prior.parent/"plan.json")["parent"]!=parent:
        raise ValueError("Parent changed")
    tok=AutoTokenizer.from_pretrained(parent,local_files_only=True)
    tok.padding_side="right"
    ds=datasets(teacher,tok)
    queries=eval_queries(teacher,prior,tok)
    if queries!=read(root/"queries.json"):
        raise ValueError("Different evaluation set")
    for seed in SEEDS:
        expected=None
        for arm in ARMS:
            folder=root/f"{seed}_{arm}"
            folder.mkdir()
            set_seed(seed)
            base=gpu_load(parent,tok)
            if seed==SEEDS[0] and arm==ARMS[0]:
                (root/"parent").mkdir()
                evaluate(base,tok,queries,root/"parent")
            set_seed(seed)
            model=get_peft_model(base,lora_config(64,.05))
            initial=state_hash(model)
            if expected is not None and initial!=expected:
                raise RuntimeError("Different initial policies")
            expected=initial
            with (folder/"updates.jsonl").open("x",buffering=1) as log:
                train(model,tok,ds[arm],seed,log)
            final=state_hash(model)
            if initial==final:
                raise RuntimeError("Adapter did not change")
            model.save_pretrained(folder/"adapter",save_embedding_layers=False)
            evaluate(model,tok,queries,folder)
            with (folder/"complete.json").open("x") as f:
                json.dump(dict(initial=initial,final=final,seed=seed,arm=arm,
                               replies=sha(folder/"replies.jsonl"),updates=sha(folder/"updates.jsonl")),f)
            del model,base
            gc.collect()
            torch.cuda.empty_cache()
    with (root/"complete.json").open("x") as f:
        json.dump({str(p.relative_to(root)):sha(p) for p in root.glob("*/replies.jsonl")},f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("project",type=Path)
    args=cli.parse_args()
    run(args.root,args.project)
