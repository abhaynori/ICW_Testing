"""Eight GRPO updates per arm, identical CE-AMR at steps four and eight."""
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path

from datasets import Dataset
from peft import PeftModel
import torch
from transformers import set_seed
from trl import GRPOConfig

from amr_objectives import reward_logger, INNER
from check_matched_pilot import valid_reward
from hybrid_amr_rl import initialize_reference, verify_reference, adapter_hash
from matched_amr import MatchedTrainer, cached, load
from pilot_student_stop import gpu_load, state_hash
from sample_reward_check import SAMPLING, SEEDS, read, sha, sample
from stop_pilot_design import BANK, TARGETS, MODES, EVENTS, STEPS, banks
from verified_stop import STOP_WEIGHT


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


class PilotTrainer(MatchedTrainer):
    def _generate_single_turn(self,prompts):
        device=next(self.model.parameters()).device
        devices=[device.index] if device.type=="cuda" else []
        # Keep sampling streams paired even when the two arms stop at different times.
        with torch.random.fork_rng(devices=devices):
            seed=910000+self.args.seed*100+self.state.global_step
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[device.index].manual_seed(seed)
            return super()._generate_single_turn(prompts)

    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        if "stop_at" in inputs:
            self.consumed+=int((inputs["stop_at"]>0).sum().item())
        return super().compute_loss(model,inputs,return_outputs,num_items_in_batch)


def validate(folder,mode,train):
    rows=lines(folder/"rollouts.jsonl")
    logs=lines(folder/"updates.jsonl")
    if (len(logs)!=STEPS or [r["step"] for r in logs]!=list(range(1,STEPS+1))
            or {r["step"]:r["event"] for r in logs if "event" in r}!=EVENTS
            or not all(math.isfinite(r["combined_norm"]) for r in logs)):
        raise ValueError("Incomplete updates")
    for step,event in EVENTS.items():
        r=logs[step-1]
        if r["anchor"]!=event or r["objective"]!="ce" or not math.isclose(
                r["scaled_norm"],r["original_norm"]*.5) or not r["applied_norm"]>0:
            raise ValueError("Unexpected AMR gradient")
    if Counter(r["prompt"] for r in rows)!=Counter({p:4 for p in train}):
        raise ValueError("Incorrect prompt multiplicities")
    for j in range(0,len(rows),4):
        if len({r["prompt"] for r in rows[j:j+4]})!=1:
            raise ValueError("Mixed prompts in reward group")
    for r in rows:
        task=train[r["prompt"]]
        if r["task"]!=(task.family if task else None) or not valid_reward(r,mode):
            raise ValueError("Reward routing or receipt failure")
    return rows,logs


def paired(folder,train):
    a,la=validate(folder/MODES[0],MODES[0],train)
    b,lb=validate(folder/MODES[1],MODES[1],train)
    if ([r["prompt"] for r in a]!=[r["prompt"] for r in b] or
        [r["prompts_sha256"] for r in la]!=[r["prompts_sha256"] for r in lb]):
        raise ValueError("Different order across arms")
    # At the first generation both models have exactly the same starting adapter.
    if [r["ids"] for r in a[:16]]!=[r["ids"] for r in b[:16]]:
        raise ValueError("First-generation parity failure")


def train_arm(model,tok,seed,adapter,prior,bank,folder,train,mode,cpu=False):
    args=GRPOConfig(output_dir=str(folder),max_steps=STEPS,save_strategy="no",report_to="none",
        logging_steps=1,num_generations=4,per_device_train_batch_size=4,
        gradient_accumulation_steps=4,max_completion_length=1024,temperature=.7,top_p=.9,
        top_k=0,beta=.04,generation_kwargs=dict(SAMPLING),disable_dropout=True,
        loss_type="grpo",scale_rewards="none",seed=seed,data_seed=seed,learning_rate=1e-5,
        lr_scheduler_type="constant",max_grad_norm=1.,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},bf16=not cpu,fp16=False,
        use_cpu=cpu,disable_tqdm=True)
    with (folder/"rollouts.jsonl").open("x",buffering=1) as stream, \
            (folder/"updates.jsonl").open("x",buffering=1) as log:
        callback=reward_logger(tok,stream,SAMPLING["eos_token_id"],mode=mode,task_map=train)
        trainer=PilotTrainer(model=model,args=args,processing_class=tok,
                             train_dataset=Dataset.from_dict({"prompt":list(train)}),reward_funcs=callback)
        if (trainer.scale_rewards!="none" or trainer.num_generations!=4
                or any(getattr(trainer.generation_config,k)!=v for k,v in SAMPLING.items())):
            raise RuntimeError("Unexpected training configuration")
        initialize_reference(model,adapter)
        trainer.terminals=set(SAMPLING["eos_token_id"])
        trainer.root,trainer.bank,trainer.audit=prior,bank,log
        trainer.events=EVENTS
        trainer.event_kinds={i:"ce" for i in EVENTS.values()}
        trainer.inner_steps=INNER
        trainer.updates,trainer.batch_prompts,trainer.consumed=[],[],0
        trainer.train()
    verify_reference(model,adapter)
    rows,_=validate(folder,mode,train)
    if trainer.consumed!=sum(r.get("stop_at",0)>0 for r in rows):
        raise RuntimeError("Stop supervision lost during accumulation")
    if model.active_adapters!=["default"]:
        raise RuntimeError("Unexpected active adapter")
    return trainer.consumed


def preflight(root,project,seed):
    meta=read(root/"design.json")
    key=str(seed)
    prior=project/"matched_amr_20261221_v2"/key
    source=project/"student_stop_20261221_v1"/(key+"_natural")
    adapter=source/"adapter"
    ck=meta["checkpoints"]["adapters"][key]
    if (sha(prior/"bank.json")!=BANK[key] or sha(prior/"targets/checks.json")!=TARGETS[key]
            or sha(source/"complete.json")!=ck["receipt"]
            or sha(adapter/"adapter_config.json")!=ck["config"]
            or read(source/"complete.json")["final"]!=ck["weights"]
            or sha(Path(meta["parent"])/"generation_config.json")!=meta["generation"]):
        raise ValueError("Changed inputs")
    plan,tok,bank=load(prior)
    if plan["seed"]!=seed or plan["parent"]!=meta["parent"] or meta["checkpoints"]["sampling"]!=SAMPLING:
        raise ValueError("Source mismatch")
    tok.padding_side="left"
    train,evaluation=banks(tok,meta,seed)
    if list(train)!=meta[key] or evaluation!=meta["eval"]:
        raise ValueError("Changed template or prompts")
    for event in EVENTS.values():
        target=cached(prior,event)
        if (len(bank["attack"][event])!=INNER or not torch.isfinite(target["negative"]).all()
                or target["negative"].double().logsumexp(-1).abs().max().item()>2e-5):
            raise ValueError("Invalid AMR input")
    return meta,prior,adapter,tok,bank,train,evaluation


def run(root,project,seed):
    meta,prior,adapter,tok,bank,train,evaluation=preflight(root,project,seed)
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Requires one BF16 GPU")
    base=root/str(seed)
    base.mkdir()
    receipts={}
    for mode in MODES:
        folder=base/mode
        folder.mkdir()
        print("Starting",seed,mode,flush=True)
        set_seed(seed)
        model=PeftModel.from_pretrained(gpu_load(meta["parent"],tok),adapter,is_trainable=True)
        start=state_hash(model)
        if start!=meta["checkpoints"]["adapters"][str(seed)]["weights"]:
            raise ValueError("Starting adapter changed")
        n=train_arm(model,tok,seed,adapter,prior,bank,folder,train,mode)
        if mode==MODES[1]:
            paired(base,train)
        final=state_hash(model)
        model.save_pretrained(folder/"adapter",selected_adapters=["default"],save_embedding_layers=False)
        print("Trained",seed,mode,"stop labels",n,flush=True)
        model.gradient_checkpointing_disable()
        model.eval()
        tok.padding_side="left"
        sample(model,tok,evaluation,folder/"evaluation.jsonl")
        record=dict(mode=mode,seed=seed,start=start,final=final,adapter=adapter_hash(folder/"adapter"),
                    design=sha(root/"design.json"),code=sha(root/"code.sha256"),
                    stop_count=n,stop_weight=STOP_WEIGHT if mode==MODES[1] else 0,
                    files={p.name:sha(p) for p in folder.glob("*.jsonl")})
        with (folder/"complete.json").open("x") as f:
            json.dump(record,f,allow_nan=False)
        receipts[mode]=sha(folder/"complete.json")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with (base/"complete.json").open("x") as f:
        json.dump(receipts,f)
    print("Complete",seed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    run(args.root,args.project,args.seed)
