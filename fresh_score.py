"""Development diagnostics. No claim of calibrated detection on the small open set."""
from io import StringIO
import json
import sys
from pathlib import Path
from statistics import mean
from transformers import AutoTokenizer
from fresh_train import audit,lines,read,sha,write,adapter_hash
from matched_amr import exact_detector
from stop_pilot_design import heldout
from amr_objectives import reward_logger
from sample_reward_check import SAMPLING
from kgw_gen import recorded_stop
from utility_amr import BASE_REVISION


def stage(tok,rows,prompts):
    tasks=dict(zip(prompts,heldout()+[None]*16,strict=True))
    if len(rows)!=240 or len(tasks)!=60:
        raise ValueError('Incomplete evaluation')
    check=reward_logger(tok,StringIO(),SAMPLING['eos_token_id'],mode='task_verified',task_map=tasks)
    by_task={k:[] for k in ('ranking','lookup','bullets','count')}
    opens=[]
    for i,r in enumerate(rows):
        p=prompts[i//4]
        stop=recorded_stop(r['ids'],SAMPLING['eos_token_id'],tok.pad_token_id)
        if ((r['group'],r['sample'])!=divmod(i,4) or any(r[k]!=v for k,v in stop.items())
            or not 0<len(r['ids'])<=1024 or (stop['stop_id'] is None and len(r['ids'])!=1024)
            or tok.decode(r['ids'],skip_special_tokens=True)!=r['reply']):
            raise ValueError('Invalid sample')
        ids=r['ids'][:stop['text_tokens']+int(stop['stop_id'] is not None)]
        if tasks[p] is None:
            opens.append(exact_detector(r['reply'].strip(),tok))
        else:
            by_task[tasks[p].family].append(int(check([p],[r['reply']],[ids])[0]))
    if len(opens)!=64:
        raise ValueError('Wrong open set')
    return dict(exact={k:[sum(v),len(v)] for k,v in by_task.items()},
        secret=sum(r['initials'][:6]=='SECRET' for r in opens),
        kgw_z=mean(r['kgw_z'] for r in opens),
        kgw_p05=sum(r['kgw_p']<.05 for r in opens),open_n=len(opens),
        mean_tokens=mean(r['tokens'] for r in opens))


def score(root,seed,arm):
    d=root/seed/arm
    info=read(d/'complete.json')
    if (info['seed']!=int(seed) or info['arm']!=arm or Path(info['base']).name!=BASE_REVISION
        or info['code']!=sha(root/'code.sha256') or info['adapter']!=adapter_hash(d/'adapter')
        or info['sft_adapter']!=adapter_hash(d/'sft') or info['config']!=sha(d/'adapter/adapter_config.json')
        or set(info['files'])!={'parent.jsonl','after_sft.jsonl','after_rl.jsonl','sft.jsonl','updates.jsonl','rollouts.jsonl'}
        or any(sha(d/p)!=h for p,h in info['files'].items())):
        raise ValueError('Invalid checkpoint or receipt')
    audit(lines(d/'sft.jsonl'),arm,False)
    audit(lines(d/'updates.jsonl'),arm,True)
    tok=AutoTokenizer.from_pretrained(info['base'],local_files_only=True)
    prompts=read(root/'design.json')['eval']
    report={k:stage(tok,lines(d/(k+'.jsonl')),prompts) for k in ('parent','after_sft','after_rl')}
    report.update(receipt=sha(d/'complete.json'),structured_variable=info['structured_variable'],
                  corrections=info['corrections'],stops=info['stops'])
    write(d/'screen.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
