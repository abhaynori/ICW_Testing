"""Inference only on the two audited SFT adapters. No training or reward selection."""
import argparse
import gc
import json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoTokenizer, GenerationConfig

from pilot_student_stop import state_hash, gpu_load, read, sha, SEEDS
from kgw_gen import check_natural_config, recorded_stop

CAP=1024
N=32
K=4
BATCH=16
SAMPLING=dict(do_sample=True,temperature=.7,top_p=.9,top_k=0,repetition_penalty=1.,
              use_cache=True,min_new_tokens=0,max_new_tokens=CAP,pad_token_id=151643,
              eos_token_id=[151645,151643])


def user_query(p):
    if p.count("<|im_start|>user\n")!=1 or not p.endswith("<|im_end|>\n<|im_start|>assistant\n"):
        raise ValueError("Invalid user turn")
    return p.split("<|im_start|>user\n")[1].split("<|im_end|>")[0].strip()


def take(prompts,used,queries):
    selected=[]
    seen=set()
    queries=set(queries).union(user_query(p) for p in used)
    for p in prompts:
        if p in used:
            continue
        q=user_query(p)
        if not q or q in seen or q in queries:
            continue
        selected.append(p)
        seen.add(q)
        if len(selected)==N:
            return selected
    raise ValueError("Too few fresh prompts")


def prompts(root,project):
    prior=project/"matched_amr_20261221_v2/42/bank.json"
    spec=read(root/"inputs.json")
    if sha(prior)!=spec["bank"]:
        raise ValueError("Changed bank")
    bank=take(read(prior)["prompts"],set(spec["used"]),set(spec["queries"]))
    if bank!=spec["expected_prompts"]:
        raise ValueError("Unexpected prompt order")
    return bank


@torch.inference_mode()
def sample(model,tok,bank,path):
    model.eval()
    cfg=model.generation_config
    check_natural_config(cfg)
    if set(cfg.eos_token_id)!={151645,151643} or tok.pad_token_id!=151643:
        raise ValueError("Unexpected Qwen stop or padding")
    generation=GenerationConfig(**SAMPLING,bos_token_id=getattr(tok,"bos_token_id",None))
    texts=[p for p in bank for _ in range(K)]
    with path.open("x",buffering=1) as out:
        for i in range(0,len(texts),BATCH):
            x=tok(texts[i:i+BATCH],padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
            if x["input_ids"].shape[1]>384:
                raise ValueError("Long prompt")
            torch.manual_seed(261221+i)
            y=model.generate(**x,generation_config=generation,**SAMPLING)
            for j,ids in enumerate(y[:,x["input_ids"].shape[1]:].tolist(),i):
                meta=recorded_stop(ids,cfg.eos_token_id,tok.pad_token_id)
                if meta["stop_id"] is None and len(ids)!=CAP:
                    raise ValueError("Early termination")
                text=tok.decode(ids,skip_special_tokens=True)
                out.write(json.dumps(dict(group=j//K,sample=j%K,reply=text,ids=ids,**meta))+"\n")
            print(path.name,i+BATCH,flush=True)


def run(root,project,bank_loader=prompts):
    source=project/"student_stop_20261221_v1"
    bank=bank_loader(root,project)
    spec=read(root/"inputs.json")
    parent=spec["parent"]
    tok=AutoTokenizer.from_pretrained(parent,local_files_only=True,padding_side="left")
    (root/"prompts.json").write_text(json.dumps(bank))
    files=["prompts.json","inputs.json","generation.json"]
    provenance={"sampling":SAMPLING,"adapters":{}}
    if sha(Path(parent)/"generation_config.json")!=spec["parent_generation"]:
        raise ValueError("Unexpected parent generation config")
    for seed in SEEDS:
        path=source/f"{seed}_natural"
        adapter_config=sha(path/"adapter/adapter_config.json")
        if sha(path/"complete.json")!=spec[str(seed)] or adapter_config!=spec["adapter_config"][str(seed)]:
            raise ValueError("Changed student receipt")
        model=PeftModel.from_pretrained(gpu_load(parent,tok),path/"adapter",is_trainable=True)
        # Match the trainable tensor hash taken just before saving the adapter.
        final=state_hash(model)
        if final!=read(path/"complete.json")["final"] or final!=spec["weights"][str(seed)]:
            raise ValueError("Changed student adapter")
        provenance["adapters"][str(seed)]={"weights":final,"receipt":sha(path/"complete.json"),
                                          "config":adapter_config}
        model.requires_grad_(False)
        name=f"{seed}.jsonl"
        sample(model,tok,bank,root/name)
        files.append(name)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (root/"generation.json").write_text(json.dumps(provenance))
    with (root/"complete.json").open("x") as f:
        json.dump({p:sha(root/p) for p in files},f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("project",type=Path)
    args=cli.parse_args()
    run(args.root,args.project)
