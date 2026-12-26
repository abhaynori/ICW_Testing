"""Fresh unmarked student. Isolated pilot with explicit acquisition and rehearsal controls."""
import argparse
import gc
import json
import math
from pathlib import Path
from collections import Counter
from datasets import Dataset
from peft import PeftModel,get_peft_model
import torch
from transformers import set_seed,AutoTokenizer
from trl import GRPOConfig

from amr_objectives import INNER, norm, rehearse
from hybrid_amr_rl import initialize_reference, verify_reference, adapter_hash
from hybrid_amr_timing import lora_config, write, gpu_load
from pilot_student_stop import state_hash, order, datasets
from sample_reward_check import SAMPLING, SEEDS, read, sha, sample, user_query
from stop_pilot_design import BANK,TARGETS,STEPS,banks
from sft_train import SFTDataCollator
from run_stop_pilot import PilotTrainer, lines
from matched_amr import cached
from fresh_objectives import ARMS,schedule,inject,callback_for,corrective_loss,pair_positions
from utility_amr import BASE_REVISION
from placement_robustness import INPUTS


class FreshTrainer(PilotTrainer):
    def rehearse(self,policy,step):
        groups=self.reward_funcs[0].groups
        # TRL shuffles and splits each 16-completion generation batch internally.
        # Use its actual recorded four groups, once at the optimizer boundary.
        prompts=list(groups)[4*(step-1):]
        if len(prompts)!=4:
            raise ValueError('Expect four GRPO prompts per optimizer step')
        tok=self.processing_class
        params=tuple(p for p in policy.parameters() if p.requires_grad)
        count=sum(groups[p]['fallback'] for p in prompts)
        result=dict(corrections=count)
        if count:
            loss=corrective_loss(policy,tok,self.tasks,prompts,groups)
            gradients=torch.autograd.grad(loss,params)
            magnitude=norm(gradients)
            if not 0<magnitude<math.inf:
                raise ValueError('Invalid corrective gradient')
            result.update(correction_loss=loss.item(),correction_norm=magnitude)
            for p,g in zip(params,gradients,strict=True):
                p.grad.add_(g)
            del loss,gradients
        if step in (4,8):
            i=step//4-1
            result.update(rehearse(policy,tok,self.bank,cached(self.root,i),i,'anchor',
                                    self.args.seed,self.inner_steps))
        events=schedule(self.arm)[1]
        if step in events:
            result.update(inject(policy,tok,self.bank,events[step],self.args.seed,self.arm,self.inner_steps))
        return result


def train_sft(model,tok,data,seed,log,bank,arm,inner=INNER):
    events=schedule(arm)[0]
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
        info=inject(model,tok,bank,events[step],seed,arm,inner) if step in events else {}
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        if norm<=0:
            raise RuntimeError("No student gradient")
        opt.step()
        log.write(json.dumps(dict(step=step,indices=indices,loss=loss_total,norm=norm,
                                  tokens=token_count,**info),allow_nan=False)+"\n")
    model.gradient_checkpointing_disable()



def train_arm(model,tok,seed,adapter,prior,bank,folder,train,arm,cpu=False,inner=INNER):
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
        callback=callback_for(tok,stream,SAMPLING["eos_token_id"],train,arm!="binary",correction=arm!="partial")
        trainer=FreshTrainer(model=model,args=args,processing_class=tok,
                             train_dataset=Dataset.from_dict({"prompt":list(train)}),reward_funcs=callback)
        if (trainer.scale_rewards!="none" or trainer.num_generations!=4
                or any(getattr(trainer.generation_config,k)!=v for k,v in SAMPLING.items())):
            raise RuntimeError("Unexpected training configuration")
        initialize_reference(model,adapter)
        trainer.terminals=set(SAMPLING["eos_token_id"])
        trainer.root,trainer.bank,trainer.audit=prior,bank,log
        trainer.events={i:i for i in range(1,STEPS+1)}
        trainer.tasks,trainer.arm=train,arm
        trainer.inner_steps=inner
        trainer.updates,trainer.batch_prompts,trainer.consumed=[],[],0
        trainer.train()
    verify_reference(model,adapter)
    rows=lines(folder/'rollouts.jsonl')
    if (len(rows)!=128 or Counter(r['prompt'] for r in rows)!=Counter({k:4 for k in train})
        or len(callback.groups)!=32 or trainer.consumed!=sum(r['stop_at']>0 for r in rows)
        or sum(g['fallback'] for g in callback.groups.values())!=sum(r['corrections'] for r in trainer.updates)):
        raise ValueError('Prompt, stop or correction count mismatch')
    return dict(stops=trainer.consumed,corrections=sum(g['fallback'] for g in callback.groups.values()),
                structured_variable=sum(v['variable'] for p,v in callback.groups.items() if train[p] is not None))


def audit(records,arm,rl):
    steps=schedule(arm)[int(rl)]
    if [r['step'] for r in records]!=list(range(1,9 if rl else 13)):
        raise ValueError('Incomplete steps')
    if {r['step']:r['event'] for r in records if 'event' in r}!=steps:
        raise ValueError('Incorrect intervention')
    if [r['step'] for r in records if 'anchor' in r]!=([4,8] if rl else []):
        raise ValueError('Anchor timing')
    for r in records:
        if 'event' in r:
            if (r['inner']!=(0 if arm=='direct' else INNER)
                or not math.isclose(r['scale']*r['replay_norm'],.5*r['before'])
                or ('green' in r)!=(arm in ('direct','dual'))
                or not math.isclose(r['after'],r['combined_norm' if rl else 'norm'],rel_tol=1e-5)):
                raise ValueError('Unverified rehearsal')
        if any(not math.isfinite(x) for x in r.values() if isinstance(x,float)):
            raise ValueError('Nonfinite log')


def prepare(prior, teacher, design, tok, seed):
    key=str(seed)
    if (sha(prior/'bank.json')!=BANK[key] or sha(prior/'targets/checks.json')!=TARGETS[key]
        or sha(prior/'evaluation/inputs.json')!=INPUTS[seed]
        or sha(teacher/'candidates.jsonl')!='a12701ca8bcb69f55074fbf54e75d13d8ec41421937461e4f92702f7e89b4360'
        or sha(design)!='95e4a205bf8c634c0101e6db05d397986e6b0844685a771e430a83e9d5b6b62c'):
        raise ValueError('Archived input hashes changed')
    plan=read(prior/'plan.json')
    if sha(prior/'plan.json')!=read(prior/'targets/checks.json')['plan']:
        raise ValueError('Wrong target provenance')
    spec=read(prior/'evaluation/inputs.json')
    if (plan['teacher']!=spec['control'] or Path(plan['teacher']).name!=BASE_REVISION
        or plan['parent']==plan['teacher'] or spec['seed']!=seed or plan['seed']!=seed
        or sha(prior/'evaluation/attack.json')!=spec['attack_sha256']):
        raise ValueError('Wrong clean base or split')
    meta=read(design)
    train,dev=banks(tok,meta,seed)
    if (list(train)!=meta[key] or dev!=meta['eval'] or tok.eos_token_id!=151645
        or tok.convert_tokens_to_ids('<|im_end|>')!=151645 or tok.pad_token_id!=151643):
        raise ValueError('Unexpected Qwen template or prompts')
    heldout={q.strip() for s in ('calibration','evaluation') for qs in spec[s].values() for q in qs}
    heldout.update(r['query'].strip() for r in read(prior/'evaluation/attack.json'))
    data=datasets(teacher,tok)['natural']
    bank=read(prior/'bank.json')
    inner=bank.pop('inner_data')
    batches=bank.pop('inner_order')
    bank['attack']=[[[inner[j] for j in b] for b in batches[i:i+INNER]]
                    for i in range(0,8*INNER,INNER)]
    used={user_query(p) for p in train}
    for r in [*data,*inner,*[r for k in ('positive','negative') for rows in bank[k][:8] for r in rows]]:
        start=next(i for i,v in enumerate(r['labels']) if v!=-100)
        used.add(user_query(tok.decode(r['input_ids'][:start],skip_special_tokens=False)))
    if len(heldout)!=3200 or used.intersection(heldout|{user_query(p) for p in dev}):
        raise ValueError('Train/evaluation overlap')
    for i in range(8):
        if (len(bank['positive'][i])!=2 or len(bank['attack'][i])!=64
            or any(len(batch)!=4 for batch in bank['attack'][i])):
            raise ValueError('Incomplete rehearsal bank')
        for row in bank['positive'][i]:
            pair_positions(row,tok)
    return data,bank,train,dev


def run(root,project,seed,arm):
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise ValueError('Expected single BF16 GPU')
    prior=project/'matched_amr_20261221_v2'/str(seed)
    teacher=project/'student_stop_20261221_v1/teacher'
    design=project/'amr_placement_20261222_v1/design.json'
    if sha(prior/'evaluation/inputs.json')!=INPUTS[seed]:
        raise ValueError('Control manifest changed')
    base=read(prior/'evaluation/inputs.json')['control']
    if Path(base).name!=BASE_REVISION or (Path(base)/'adapter_config.json').exists():
        raise ValueError('Expected stock model')
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='right')
    data,bank,train,dev=prepare(prior,teacher,design,tok,seed)
    for i in (0,1):
        target=cached(prior,i)['negative']
        if not torch.isfinite(target).all() or target.double().logsumexp(-1).abs().max().item()>2e-5:
            raise ValueError('Invalid clean KL target')
    folder=root/str(seed)/arm
    folder.mkdir(parents=True)
    set_seed(seed)
    model=gpu_load(base,tok)
    tok.padding_side='left'
    sample(model,tok,dev,folder/'parent.jsonl')
    tok.padding_side='right'
    set_seed(seed)
    model=get_peft_model(model,lora_config(64,.05))
    initial=state_hash(model)
    print('Starting SFT',seed,arm,base,flush=True)
    with (folder/'sft.jsonl').open('x',buffering=1) as log:
        train_sft(model,tok,data,seed,log,bank,arm)
    audit(lines(folder/'sft.jsonl'),arm,False)
    boundary=state_hash(model)
    adapter=folder/'sft'
    model.save_pretrained(adapter,save_embedding_layers=False)
    tok.padding_side='left'
    sample(model,tok,dev,folder/'after_sft.jsonl')
    del model
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(seed)
    model=PeftModel.from_pretrained(gpu_load(base,tok),adapter,is_trainable=True)
    if state_hash(model)!=boundary or boundary==initial:
        raise ValueError('Broken SFT lineage')
    print('Starting GRPO',seed,arm,flush=True)
    stats=train_arm(model,tok,seed,adapter,prior,bank,folder,train,arm)
    audit(lines(folder/'updates.jsonl'),arm,True)
    final=state_hash(model)
    if final==boundary or model.active_adapters!=['default']:
        raise ValueError('No policy update')
    model.save_pretrained(folder/'adapter',selected_adapters=['default'],save_embedding_layers=False)
    model.gradient_checkpointing_disable()
    tok.padding_side='left'
    sample(model,tok,dev,folder/'after_rl.jsonl')
    for stage in ('parent','after_sft','after_rl'):
        if len(lines(folder/(stage+'.jsonl')))!=240:
            raise ValueError('Incomplete stage evaluation')
    write(folder/'complete.json',dict(base=base,seed=seed,arm=arm,code=sha(root/'code.sha256'),
        initial=initial,boundary=boundary,final=final,adapter=adapter_hash(folder/'adapter'),
        config=sha(folder/'adapter/adapter_config.json'),sft_adapter=adapter_hash(adapter),
        files={p.name:sha(p) for p in folder.glob('*.jsonl')},**stats))
    print('Saved',seed,arm,stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('project',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('arm',choices=ARMS)
    args=p.parse_args()
    run(args.root,args.project,args.seed,args.arm)
