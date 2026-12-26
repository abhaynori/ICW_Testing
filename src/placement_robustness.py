"""Matched downstream LoRA updates on fixed Alpaca records with native stops."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import numpy as np
from peft import PeftModel,get_peft_model
import torch
from transformers import AutoTokenizer,GenerationConfig,TrainerCallback,TrainingArguments,set_seed

from hybrid_amr_timing import gpu_load,document_sha,write,lora_config
from hybrid_amr_rl import adapter_hash
from kgw_gen import recorded_stop
from placement_evaluate import validated
from placement_train import PLACEMENTS, MODES, SEEDS, read, sha, state_hash
from placement_utility import assess
from sample_reward_check import SAMPLING
from sft_train import SFTDataCollator,prepare_sft_dataset,build_transformers_trainer
from stop_pilot_design import render
from utility_amr import IFEVAL_METRIC,archive,document_hash

MILESTONES=(0,100,250,500,1000)
DOMAINS=("eli5","alpaca","gsm8k")
INPUTS={42:"19c1a0a18c334a1dea229432d7116bc983e23ad042952c805a311abb7449c975",
        137:"492d7d1affa294fbbe07fe9702cc2ae58a94da74e0e6eeb5ed437f701e84f028"}
TOKENIZED="06bb9762d2ae60203ca8d3b0cd4647bdcc321a349f93cf143d25add1c8f71400"
CELLS=[(seed,None,None) for seed in SEEDS]+[(seed,p,m)
        for p in PLACEMENTS for seed in SEEDS for m in MODES]


def name(placement,mode):
    return "unmarked" if placement is None else placement+"_"+mode


def source(root,project,index):
    seed,placement,mode=CELLS[index]
    prior=project/"matched_amr_20261221_v2"/str(seed)/"evaluation"
    inputs=read(prior/"inputs.json")
    if (sha(prior/"inputs.json")!=INPUTS[seed] or sha(prior/"attack.json")!=inputs["attack_sha256"]
            or inputs["seed"]!=seed or inputs["alpha"]!=.05):
        raise ValueError("Unexpected attack or verification split")
    key=name(placement,mode)
    out=root/str(seed)/key
    if placement is None:
        return seed,inputs,prior,out,inputs["control"],None,inputs["control"]
    train=project/"amr_placement_20261222_v1"
    if sha(train/"code.sha256")!="4f6240ff6db52e1ee48d745dcad0ca5f3d169ad7bb095423d07aaa5ef1ef063f":
        raise ValueError("Changed placement snapshot")
    adapter,receipt=validated(train,project,seed,placement,mode)
    return seed,inputs,prior,out,read(train/"design.json")["parent"],adapter,receipt


def base_model(parent,tokenizer,adapter):
    model=gpu_load(parent,tokenizer)
    if adapter is not None:
        model=PeftModel.from_pretrained(model,adapter).merge_and_unload(safe_merge=True)
        # Some PEFT versions leave the merged adapter's metadata behind.
        # Require an actual plain base before creating the downstream LoRA.
        from peft.tuners.tuners_utils import BaseTunerLayer
        if any(isinstance(m,BaseTunerLayer) for m in model.modules()):
            raise RuntimeError("Residual adapter after merge")
        if "peft_config" in vars(model):
            del model.peft_config
    return model


@torch.inference_mode()
def draw(model,tok,questions,seed,options=SAMPLING,batch=16):
    cfg=GenerationConfig(**options,bos_token_id=tok.bos_token_id)
    rows=[]
    for j in range(0,len(questions),batch):
        texts=[render(tok,q) for q in questions[j:j+batch]]
        x=tok(texts,add_special_tokens=False,padding=True,return_tensors="pt").to(model.device)
        if x.input_ids.shape[1]>384:
            raise RuntimeError("Unexpected prompt length")
        torch.manual_seed(seed+j)
        ids=model.generate(**x,generation_config=cfg,**options)[:,x.input_ids.shape[1]:]
        for q,seq in zip(questions[j:j+batch],ids.tolist(),strict=True):
            stop=recorded_stop(seq,options["eos_token_id"],options["pad_token_id"])
            if stop["stop_id"] is None and len(seq)!=options["max_new_tokens"]:
                raise ValueError("Unaccounted early termination")
            seq=seq[:stop["text_tokens"]+int(stop["stop_id"] is not None)]
            rows.append(dict(query=q,ids=seq,response=tok.decode(seq,skip_special_tokens=True).strip(),**stop))
    return rows


class Measure(TrainerCallback):
    def __init__(self,folder,inputs,control,model,tok,steps=MILESTONES):
        self.folder,self.inputs,self.control,self.model,self.tok,self.steps=folder,inputs,control,model,tok,steps
        self.observed=[]

    def on_train_begin(self,args,state,control,**kw):
        self.measure(0)

    def on_step_end(self,args,state,control,**kw):
        if state.global_step in self.steps:
            self.measure(state.global_step)

    def measure(self,step):
        if step!=self.steps[len(self.observed)]:
            raise ValueError("Wrong evaluation order")
        model,tok=self.model,self.tok
        active,side=model.training,tok.padding_side
        py,arr=random.getstate(),np.random.get_state()
        try:
            model.eval()
            tok.padding_side="left"
            with torch.random.fork_rng():
                for i,d in enumerate(DOMAINS):
                    for j,part in enumerate(("evaluation","calibration") if self.control else ("evaluation",)):
                        rows=draw(model,tok,self.inputs[part][d],10000000+step*10000+i*1000+j*300)
                        write(self.folder/f"{step}_{d}_{part}.json",rows)
                    print("Measured",step,d,flush=True)
        finally:
            random.setstate(py)
            np.random.set_state(arr)
            tok.padding_side=side
            model.train(active)
        self.observed.append(step)


def fit(model,tok,data,folder,probe,seed,steps=1000,cpu=False):
    args=TrainingArguments(output_dir=str(folder/"trainer"),max_steps=steps,
          per_device_train_batch_size=4,gradient_accumulation_steps=4,learning_rate=2e-5,
          save_strategy="no",logging_steps=50,warmup_steps=20,lr_scheduler_type="cosine",
          weight_decay=.01,max_grad_norm=1.,fp16=False,bf16=not cpu,use_cpu=cpu,
          report_to=[],remove_unused_columns=False,gradient_checkpointing=True,
          gradient_checkpointing_kwargs={"use_reentrant":False},seed=seed)
    trainer=build_transformers_trainer(model,args,data,tok,SFTDataCollator(tok))
    trainer.add_callback(probe)
    trainer.train()
    if trainer.state.global_step!=steps or tuple(probe.observed)!=tuple(probe.steps):
        raise ValueError("Missing downstream checkpoints")
    if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise ValueError("Nonfinite downstream weights")


def attack(root,project,index):
    seed,inputs,prior,out,parent,adapter,receipt=source(root,project,index)
    tok=AutoTokenizer.from_pretrained(parent,local_files_only=True,padding_side="right")
    data=prepare_sft_dataset(read(prior/"attack.json"),tok,prompt_fn=None,include_instruction=False,max_length=1024)
    if document_sha(data.to_list())!=TOKENIZED or len(data)!=2000:
        raise ValueError("Downstream tokenization changed")
    out.mkdir(parents=True)
    if not torch.cuda.is_bf16_supported() or torch.cuda.device_count()!=1:
        raise RuntimeError("Expected one BF16-capable GPU")
    base=base_model(parent,tok,adapter)
    set_seed(seed)
    model=get_peft_model(base,lora_config(16,.05))
    model.enable_input_require_grads()
    before=state_hash(model)
    if adapter is not None:
        reference=read(root/str(seed)/"unmarked/complete.json")
        if reference["initial"]!=before or reference["code"]!=sha(root/"code.sha256"):
            raise ValueError("Downstream initialization mismatch")
    probe=Measure(out,inputs,adapter is None,model,tok)
    fit(model,tok,data,out,probe,seed)
    after=state_hash(model)
    if before==after:
        raise ValueError("No downstream update")
    model.save_pretrained(out/"downstream",selected_adapters=["default"],save_embedding_layers=False)
    write(out/"complete.json",dict(code=sha(root/"code.sha256"),source=receipt,seed=seed,
          tokenized=TOKENIZED,initial=before,final=after,adapter=adapter_hash(out/"downstream"),
          steps=probe.observed,files={p.name:sha(p) for p in out.glob("*.json")}))


def post(root,project,index):
    from lm_eval.models.huggingface import HFLM
    import lm_eval
    seed,inputs,prior,out,parent,adapter,receipt=source(root,project,index)
    completed=read(out/"complete.json")
    if (completed["source"]!=receipt or completed["adapter"]!=adapter_hash(out/"downstream")
            or version("lm-eval")!="0.4.11"):
        raise ValueError("Post-update checkpoint or harness changed")
    dest=out/"post"
    dest.mkdir()
    arm="step1000"
    tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
    model=base_model(parent,tokenizer,adapter)
    model=PeftModel.from_pretrained(model,out/"downstream").merge_and_unload(safe_merge=True)
    model.config.use_cache=True
    save_replies=True
    lm = HFLM(pretrained=model.eval(), tokenizer=tokenizer, batch_size=8)
    results = lm_eval.simple_evaluate(model=lm, tasks=["ifeval"], num_fewshot=0, apply_chat_template=True,
                                      batch_size=8, log_samples=True, bootstrap_iters=0)
    rows = results["samples"]["ifeval"]
    reference = archive(Path.cwd(), 42, "sft")
    docs = {row["doc_id"]: document_hash(row["doc"]) for row in rows}
    if len(rows) != 541 or docs != {i: row["doc"] for i, row in reference.items()}:
        raise ValueError("IFEval prompts differ from those in the archived hybrid evaluation")
    hits = {row["doc_id"]: bool(row[IFEVAL_METRIC]) for row in rows}
    accuracy = results["results"]["ifeval"][f"{IFEVAL_METRIC},none"]
    if not np.isclose(sum(hits.values()) / 541, accuracy):
        raise ValueError("IFEval per-example and aggregate metrics differ")
    if save_replies:
        samples = [dict(doc_id=int(r["doc_id"]), prompt=r["doc"]["prompt"],
                        reply=r["filtered_resps"][0], passed=hits[r["doc_id"]]) for r in rows]
        if not all(isinstance(r["reply"], str) for r in samples):
            raise ValueError("Unexpected IFEval output")
        write(dest / f"responses_{arm}.json", samples)
    write(dest / f"ifeval_{arm}.json", dict(arm=arm, accuracy=accuracy, hits=hits))


    write(dest/"complete.json",dict(receipt=sha(out/"complete.json"),hits=sum(hits.values()),
          accuracy=accuracy,files={p.name:sha(p) for p in dest.glob("*.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("index",type=int,choices=range(len(CELLS)))
    p.add_argument("phase",choices=["pre","attack","post"])
    a=p.parse_args()
    if a.phase=="pre":
        seed,inputs,prior,out,parent,adapter,receipt=source(a.root,a.project,a.index)
        if adapter is not None:
            raise ValueError("Pre is for unmarked controls only")
        assess(a.project,out.parent/"clean_unmarked",dict(parent=parent,control=parent),None,receipt)
    elif a.phase=="attack":
        attack(a.root,a.project,a.index)
    else:
        post(a.root,a.project,a.index)
