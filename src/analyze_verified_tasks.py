"""Replay four reward modes and count usable gradient groups. No model training."""
from collections import Counter
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer
from amr_objectives import reward_logger
from analyze_reward_check import validate_row, verify
from check_matched_pilot import valid_reward
from matched_amr import exact_detector
from sample_reward_check import N,K,SEEDS,user_query
from verified_tasks import generate,PILOT_SEED,FAMILIES
from verify_task_answers import crosscheck

MODES=("original","bounded64","task_control","task_verified")


def summarize(rows):
    result=[]
    for seed in SEEDS:
        for family in (*FAMILIES,"all"):
            selected=[r for r in rows if r["seed"]==seed and family in ("all",r["family"])]
            groups={}
            for r in selected:
                groups.setdefault(r["group"],[]).append(r)
            if len(groups)!=(N if family=="all" else N//4):
                raise ValueError("Incomplete task families")
            counts=Counter()
            top={m:[] for m in MODES}
            for g in groups.values():
                if sorted(r["sample"] for r in g)!=list(range(K)):
                    raise ValueError("Incomplete group")
                hits=sum(r["correct"] for r in g)
                counts[hits]+=1
                for mode in MODES:
                    best=max(r[mode] for r in g)
                    winners=[r for r in g if best-r[mode]<=1e-6]
                    top[mode].append(mean(int(r["correct"]) for r in winners))
            mixed=len(groups)-counts[0]-counts[K]
            if sum(top["task_verified"])!=len(groups)-counts[0]:
                raise ValueError("Incorrect exact-reward ordering")
            result.append(dict(seed=seed,family=family,n=len(selected),
                   clean=sum(r["reason"]=="clean" for r in selected),
                   shape=sum(r["shape"] for r in selected),correct=sum(r["correct"] for r in selected),
                   groups=len(groups),none=counts[0],mixed=mixed,all_pass=counts[K],
                   **{m+"_top":mean(values) for m,values in top.items()}))
    return result


def assess(stats):
    decision={}
    for seed in SEEDS:
        rows=[r for r in stats if r["seed"]==seed and r["family"]!="all"]
        mixed=sum(r["mixed"] for r in rows)
        coverage=sum(r["mixed"]>0 for r in rows)
        decision[str(seed)]=dict(mixed=mixed,coverage=coverage,passes=mixed>=8 and coverage>=3)
    decision["signal_screen"]=all(r["passes"] for r in decision.values())
    return decision


def score(root):
    prompts=verify(root)
    tasks=generate(PILOT_SEED,N)
    crosscheck(tasks)
    if list(map(user_query,prompts))!=[t.query for t in tasks]:
        raise ValueError("Prompt ordering changed")
    mapping=dict(zip(prompts,tasks,strict=True))
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
    streams={m:StringIO() for m in MODES}
    callbacks={m:reward_logger(tok,streams[m],[151645,151643],mode=m,
             task_map=mapping if m.startswith("task_") else None) for m in MODES}
    out=[]
    for seed in SEEDS:
        rows=[json.loads(l) for l in (root/f"{seed}.jsonl").read_text().splitlines()]
        if len(rows)!=N*K:
            raise ValueError("Sample count mismatch")
        for i,row in enumerate(rows):
            g,k=divmod(i,K)
            p=prompts[g]
            text=row["reply"]
            ids=validate_row(tok,row,i)
            record=dict(seed=seed,family=tasks[g].family,group=g,sample=k,
                        tokens=row["text_tokens"],stopped=row["stop_id"] is not None)
            reasons=set()
            for m in MODES:
                stream=streams[m]
                stream.seek(0)
                stream.truncate()
                val=callbacks[m]([p],[text],[ids])[0]
                receipt=json.loads(stream.getvalue())
                reasons.add(receipt["reason"])
                if not math.isfinite(val) or (m.startswith("task_") and not valid_reward(receipt,m)):
                    raise ValueError("Invalid reward")
                record[m]=val
                if m=="task_verified":
                    record.update(shape=receipt["shape"],correct=receipt["correct"],reason=receipt["reason"])
            if len(reasons)!=1 or record["task_control"]!=record["bounded64"]:
                raise ValueError("Mismatched reference score or integrity checks")
            d=exact_detector(text.strip(),tok)
            record.update(acrostic_p=d["acrostic_p"],kgw_z=d["kgw_z"],pairs=d["unique_pairs"])
            out.append(record)
    return out


def run(root):
    rows=score(root)
    stats=summarize(rows)
    decision=assess(stats)
    for name,items in (("scores",rows),("summary",stats)):
        with (root/(name+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    (root/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
