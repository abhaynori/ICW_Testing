"""Fixed-budget CE rehearsal on the natural-stop pilot. Old snapshots stay immutable."""
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path

from datasets import Dataset
from peft import PeftModel, get_peft_model
import torch
import torch.nn.functional as F
from transformers import set_seed
from trl import GRPOConfig

from amr_objectives import reward_logger, INNER, active_positions, move, norm, RELATIVE_NORM
from check_matched_pilot import valid_reward
from hybrid_amr_rl import initialize_reference, verify_reference, adapter_hash
from hybrid_amr_timing import forward_logits, rehearsal_gradient, lora_config, write
from pilot_student_stop import gpu_load, state_hash, order, datasets
from sample_reward_check import SAMPLING, SEEDS, read, sha, sample
from stop_pilot_design import MODES, EVENTS, STEPS
from verified_stop import STOP_WEIGHT
from sft_train import SFTDataCollator
from tar_train import WeightedCollator
from run_stop_pilot import PilotTrainer, preflight, lines
from placement_utility import verify_adapter

PLACEMENTS=("neither","sft","rl","both")
NEW=("neither","sft","both")


def timing(placement):
    # The same two replay minibatches are assigned once each across both phases.
    return {"neither":({},{}),"sft":({11:0,12:1},{}),
            "rl":({},{4:0,8:1}),"both":({11:0},{8:1})}[placement]


def audit(logs,placement,stage):
    n=12 if stage=="sft" else 8
    if [r["step"] for r in logs]!=list(range(1,n+1)):
        raise ValueError("Incomplete optimizer steps")
    expected=timing(placement)[int(stage=="rl")]
    if {r["step"]:r["event"] for r in logs if "event" in r}!=expected:
        raise ValueError("Wrong AMR event timing")
    if {r["step"]:r["anchor"] for r in logs if "anchor" in r}!=({4:0,8:1} if stage=="rl" else {}):
        raise ValueError("Wrong clean retention timing")
    for r in logs:
        if not all(math.isfinite(v) for v in r.values() if isinstance(v,float)):
            raise ValueError("Nonfinite update")
        if r["step"] not in expected:
            if any(k in r for k in ("replay_norm","applied_norm","objective","replay_loss","scale")):
                raise ValueError("Unscheduled rehearsal")
            continue
        if (r["objective"]!="ce" or min(r["scale"],r["replay_norm"],r["original_norm"],r["applied_norm"])<=0
                or not math.isclose(r["scale"]*r["replay_norm"],.5*r["original_norm"])
                or not math.isclose(r["scaled_norm"],.5*r["original_norm"])
                or not math.isclose(r["applied_norm"],r["norm" if stage=="sft" else "combined_norm"],rel_tol=1e-5)):
            raise ValueError("Missing or invalid CE rehearsal")


def insert_ce(policy,tokenizer,bank,event,seed,inner):
    # No SFT anchor in the source natural student. Keep clean KL only at RL 4 and 8
    # in every arm. Use the identical replay computation as amr_objectives.rehearse.
    params=tuple(p for p in policy.parameters() if p.requires_grad)
    device=params[0].device
    collate=SFTDataCollator(tokenizer)
    positive = move(WeightedCollator(tokenizer)(bank["positive"][event]), device)
    row, pos = active_positions(positive)

    def objective(attacked):
        logits = forward_logits(attacked, positive)[row, pos]
        return F.cross_entropy(logits.float(), positive["labels"][row, pos+1])

    batches = bank["attack"][event]
    if len(batches) != inner:
        raise ValueError("Incomplete simulated attack")
    before = norm(p.grad for p in params)
    grads, loss = rehearsal_gradient(policy, params, (move(collate(b), device) for b in batches),
                                     objective, seed + 2000 + event)
    magnitude = norm(grads)
    if not all(0 < x < math.inf for x in [before, magnitude]):
        raise RuntimeError("Inactive or non-finite policy or rehearsal gradient")
    scale = RELATIVE_NORM * before / magnitude
    for p, g in zip(params, grads, strict=True):
        p.grad.add_(g, alpha=scale)
    return dict(event=event, objective="ce", replay_loss=loss,
                replay_norm=magnitude, scale=scale,
                scaled_norm=scale*magnitude, original_norm=before, applied_norm=norm(p.grad for p in params))



def train_sft(model,tok,data,seed,log,bank,placement,inner=INNER):
    events=timing(placement)[0]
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
        info=insert_ce(model,tok,bank,events[step],seed,inner) if step in events else {}
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        if norm<=0:
            raise RuntimeError("No student gradient")
        opt.step()
        log.write(json.dumps(dict(step=step,indices=indices,loss=loss_total,norm=norm,
                                  tokens=token_count,**info),allow_nan=False)+"\n")
    model.gradient_checkpointing_disable()



def check_rl(folder,mode,train,placement):
    rows=lines(folder/"rollouts.jsonl")
    logs=lines(folder/"updates.jsonl")
    audit(logs,placement,"rl")
    if (len(logs)!=STEPS or [r["step"] for r in logs]!=list(range(1,STEPS+1))
            or not all(math.isfinite(r["combined_norm"]) for r in logs)):
        raise ValueError("Incomplete updates")
    if Counter(r["prompt"] for r in rows)!=Counter({p:4 for p in train}):
        raise ValueError("Incorrect prompt multiplicities")
    for j in range(0,len(rows),4):
        if len({r["prompt"] for r in rows[j:j+4]})!=1:
            raise ValueError("Mixed prompts in reward group")
    for r in rows:
        task=train[r["prompt"]]
        if r["task"]!=(task.family if task else None) or not valid_reward(r,mode):
            raise ValueError("Reward routing or receipt failure")
    return rows



def train_arm(model,tok,seed,adapter,prior,bank,folder,train,mode,placement,cpu=False,inner=INNER):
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
        trainer.event_kinds={i:"ce" for i in timing(placement)[1].values()}
        trainer.inner_steps=inner
        trainer.updates,trainer.batch_prompts,trainer.consumed=[],[],0
        trainer.train()
    verify_reference(model,adapter)
    rows=check_rl(folder,mode,train,placement)
    if trainer.consumed!=sum(r.get("stop_at",0)>0 for r in rows):
        raise RuntimeError("Stop supervision lost during accumulation")
    if model.active_adapters!=["default"]:
        raise RuntimeError("Unexpected active adapter")
    return trainer.consumed



def source_paths(project,seed):
    return (project/"student_stop_20261221_v1"/f"{seed}_natural",
            project/"verified_stop_20261222_v1"/str(seed))


def make_sft(output,placement,meta,tok,seed,bank,source,project):
    folder=output/"sft"
    folder.mkdir()
    teacher=project/"student_stop_20261221_v1/teacher"
    if sha(teacher/"candidates.jsonl")!="a12701ca8bcb69f55074fbf54e75d13d8ec41421937461e4f92702f7e89b4360":
        raise ValueError("Teacher set changed")
    tok.padding_side="right"
    data=datasets(teacher,tok)["natural"]
    set_seed(seed)
    base=gpu_load(meta["parent"],tok)
    set_seed(seed)
    model=get_peft_model(base,lora_config(64,.05))
    if state_hash(model)!=read(source/"complete.json")["initial"]:
        raise ValueError("Initial SFT weights differ")
    with (folder/"updates.jsonl").open("x",buffering=1) as f:
        train_sft(model,tok,data,seed,f,bank,placement)
    actual=lines(folder/"updates.jsonl")
    audit(actual,placement,"sft")
    for before,after in zip(lines(source/"updates.jsonl"),actual,strict=True):
        if (before["indices"]!=after["indices"] or before["tokens"]!=after["tokens"]
            or (before["step"]<=11 and not math.isclose(before["loss"],after["loss"],rel_tol=1e-4))):
            raise ValueError("Input or common SFT trajectory drift")
    final=state_hash(model)
    if final==read(source/"complete.json")["final"]:
        raise ValueError("SFT intervention had no effect")
    model.save_pretrained(folder/"adapter",save_embedding_layers=False)
    write(folder/"complete.json",dict(placement=placement,seed=seed,final=final,
          adapter=adapter_hash(folder/"adapter"),updates=sha(folder/"updates.jsonl")))
    return folder


def run(root,project,seed,placement):
    meta,prior,original,tok,bank,train,evaluation=preflight(root,project,seed)
    source,previous=source_paths(project,seed)
    if sha(source/"updates.jsonl")!=read(source/"complete.json")["updates"]:
        raise ValueError("Invalid original SFT updates")
    audit(lines(source/"updates.jsonl"),"neither","sft")
    registry=read(root/"registry.json")
    for mode in MODES:
        verify_adapter(previous/mode,registry[str(seed)][mode],meta["parent"])
        check_rl(previous/mode,mode,train,"rl")
    output=root/str(seed)/placement
    output.mkdir(parents=True)
    boundary=source if placement=="neither" else make_sft(output,placement,meta,tok,seed,bank,source,project)
    audit(lines(boundary/"updates.jsonl"),placement,"sft")
    adapter=boundary/"adapter"
    tok.padding_side="left"
    done={}
    for mode in MODES:
        folder=output/mode
        folder.mkdir()
        gc.collect()
        torch.cuda.empty_cache()
        set_seed(seed)
        model=PeftModel.from_pretrained(gpu_load(meta["parent"],tok),adapter,is_trainable=True)
        start=state_hash(model)
        if start!=read(boundary/"complete.json")["final"]:
            raise ValueError("Incorrect SFT boundary")
        print(seed,placement,mode,"starting RL",flush=True)
        n=train_arm(model,tok,seed,adapter,prior,bank,folder,train,mode,placement)
        logs=lines(folder/"updates.jsonl")
        previous_logs=lines(previous/mode/"updates.jsonl")
        if [r["prompts_sha256"] for r in logs]!=[r["prompts_sha256"] for r in previous_logs]:
            raise ValueError("Training prompt order changed")
        def prefix(p,k):
            return [r["ids"] for r in lines(p/"rollouts.jsonl")[:16*k]]
        if placement=="neither" and prefix(folder,4)!=prefix(previous/mode,4):
            raise ValueError("Neither and RL-only diverged before first intervention")
        if mode==MODES[1] and prefix(folder,1)!=prefix(output/MODES[0],1):
            raise ValueError("Starting generation mismatch")
        final=state_hash(model)
        model.save_pretrained(folder/"adapter",selected_adapters=["default"],save_embedding_layers=False)
        model.gradient_checkpointing_disable()
        model.eval()
        sample(model,tok,evaluation,folder/"evaluation.jsonl")
        write(folder/"complete.json",dict(mode=mode,placement=placement,seed=seed,start=start,
              final=final,adapter=adapter_hash(folder/"adapter"),source=sha(boundary/"complete.json"),
              design=sha(root/"design.json"),code=sha(root/"code.sha256"),stop_count=n,
              stop_weight=STOP_WEIGHT if mode=="task_stop" else 0,
              files={p.name:sha(p) for p in folder.glob("*.jsonl")}))
        done[mode]=sha(folder/"complete.json")
        del model
    write(output/"complete.json",done)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("placement",choices=NEW)
    a=p.parse_args()
    run(a.root,a.project,a.seed,a.placement)
