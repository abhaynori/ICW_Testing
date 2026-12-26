"""Offline, no training. Check both banks and compare rewards on saved placement rollouts."""
import csv
import json
from io import StringIO
from pathlib import Path
from transformers import AutoTokenizer
from fresh_objectives import callback_for, pair_positions
from utility_amr import BASE, BASE_REVISION
from stop_pilot_design import BANK, banks, TARGETS
from pilot_teacher_stop import read,sha
from pilot_student_stop import datasets
from placement_robustness import INPUTS
from sample_reward_check import SAMPLING

def main():
    dest=Path('fresh_audit_20261226')
    snapshot=Path('amr_audit_20261222/snapshot.BdZIir/amr_placement_20261222_v1')
    old=Path('amr_audit_20261221/stop_pilot_44539829')
    tok=AutoTokenizer.from_pretrained(BASE,revision=BASE_REVISION,local_files_only=True)
    assert len(datasets(Path('amr_audit_20261221/teacher'),tok)['natural'])==86
    meta=read(snapshot/'design.json')
    out=[]
    for seed in (42,137):
        key=str(seed)
        d=dest/key
        assert sha(d/'bank.json')==BANK[key] and sha(d/'targets/checks.json')==TARGETS[key]
        assert sha(d/'evaluation/inputs.json')==INPUTS[seed]
        bank=read(d/'bank.json')
        for rows in bank['positive'][:8]:
            for r in rows:
                ix=pair_positions(r,tok)
                expected=set(zip(r['input_ids'][r['labels'].index(next(t for t in r['labels'] if t!=-100)): -3],
                                 r['input_ids'][len(r['input_ids'])-len([t for t in r['labels'] if t!=-100])+1:-2]))
                assert {(r['input_ids'][j],r['input_ids'][j+1]) for j in ix}==expected
        train,dev=banks(tok,meta,seed)
        assert list(train)==meta[key] and dev==meta['eval']
        for arm in ['neither','sft','rl','both']:
            root=old/key if arm=='rl' else snapshot/key/arm
            for mode in ('task_verified','task_stop'):
                source=root/mode/'rollouts.jsonl'
                assert sha(source)==read(source.parent/'complete.json')['files']['rollouts.jsonl']
                rows=list(map(json.loads,source.read_text().splitlines()))
                counts=dict(seed=seed,arm=arm,source=mode)
                for graded in (False,True):
                    log=StringIO()
                    cb=callback_for(tok,log,SAMPLING['eos_token_id'],train,graded)
                    vals=cb(*[[r[k] for r in rows] for k in ('prompt','reply','ids')])
                    for r,val in zip(rows,vals,strict=True):
                        if not graded or not r['task']:
                            assert abs(val-r['reward'])<1e-6
                        elif not r['shape']:
                            assert val==0
                    a=[v for k,v in cb.groups.items() if train[k] is not None]
                    assert len(a)==16
                    counts['graded' if graded else 'binary']=sum(r['variable'] for r in a)
                    if graded:
                        counts['tied_failed']=sum(r['fallback'] for r in a)
                        counts['tied_correct']=16-counts['graded']-counts['tied_failed']
                out.append(counts)
    with (dest/'offline.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print({k:sum(r[k] for r in out) for k in ('binary','graded','tied_failed','tied_correct')})
if __name__=='__main__':
    main()
