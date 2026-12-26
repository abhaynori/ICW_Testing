"""Validate and score fresh natural-student rollouts without fitting a policy."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from amr_objectives import reward_logger
from audit_matched_rollouts import punctuation
from audit_reward_length import pieces
from check_density_reward import MODES,STOPS
from hybrid_amr_rl import hybrid_reward
from kgw_gen import recorded_stop
from matched_amr import exact_detector
from research_utils import sanitize_generated_text
from sample_reward_check import read,sha,SEEDS,CAP,N,K,take,SAMPLING
from grpo_reward_audit import add_diagnostics


def verify(root):
    receipt=read(root/"complete.json")
    if set(receipt)!={"42.jsonl","137.jsonl","prompts.json","inputs.json","generation.json"} or any(
            sha(root/name)!=digest for name,digest in receipt.items()):
        raise ValueError("Unverified generation files")
    spec=read(root/"inputs.json")
    prompts=read(root/"prompts.json")
    if prompts!=spec["expected_prompts"] or prompts!=take(prompts,set(spec["used"]),set(spec["queries"])):
        raise ValueError("Repeated or overlapping prompt")
    expected={s:dict(weights=spec["weights"][s],receipt=spec[s],config=spec["adapter_config"][s])
              for s in ("42","137")}
    if read(root/"generation.json")!=dict(sampling=SAMPLING,adapters=expected):
        raise ValueError("Sampling or adapter identity mismatch")
    return prompts


def validate_row(tok,row,index):
    ids=row["ids"]
    stop=recorded_stop(ids,STOPS,151643)
    if ((row["group"],row["sample"])!=divmod(index,K)
            or not 0<len(ids)<=CAP or (stop["stop_id"] is None and len(ids)!=CAP)
            or any(row[k]!=v for k,v in stop.items())
            or tok.decode(ids,skip_special_tokens=True)!=row["reply"]):
        raise ValueError("Invalid group, response or termination")
    return ids[:stop["text_tokens"]+int(stop["stop_id"] is not None)]


def score(tok,rows,prompts):
    if len(rows)!=N*K or len(prompts)!=N:
        raise ValueError("Incomplete pilot")
    logs={m:StringIO() for m in MODES}
    guards={m:reward_logger(tok,logs[m],STOPS,mode=m) for m in MODES}
    raw={m:hybrid_reward(tok,mode=m) for m in MODES}
    oldlog=StringIO()
    oldguard=reward_logger(tok,oldlog,STOPS,check_turn_ids=False)
    prefixlog=StringIO()
    prefixguard=reward_logger(tok,prefixlog,STOPS)
    output=[]
    for i,r in enumerate(rows):
        ids=validate_row(tok,r,i)
        clean=sanitize_generated_text(r["reply"])
        short,letters,count=pieces(clean)
        scores=exact_detector(clean,tok)
        data=dict(group=r["group"],sample=r["sample"],tokens=r["text_tokens"],
                  punct=int(punctuation(clean)),sentences=count,ac=int(scores["acrostic_p"]<.05),
                  z=scores["kgw_z"],stopped=int(r["stop_id"] is not None))
        reasons=set()
        for m in MODES:
            logs[m].seek(0)
            logs[m].truncate()
            val=guards[m]([prompts[i//K]],[r["reply"]],[ids])[0]
            reasons.add(json.loads(logs[m].getvalue())["reason"])
            data[m]=val
        if len(reasons)!=1:
            raise ValueError("Inconsistent guard")
        data["reason"]=reasons.pop()
        oldlog.seek(0)
        oldlog.truncate()
        oldguard([prompts[i//K]],[r["reply"]],[ids])
        data["legacy_reason"]=json.loads(oldlog.getvalue())["reason"]
        data["bad"]=int(data["reason"]!="clean")
        data["warning"]=int(data["bad"] or not data["punct"])
        comparable=(not data["bad"] and count>6 and punctuation(short) and
                    pieces(short)[1:]==(letters,6))
        data["eligible"]=int(comparable)
        data["guarded_eligible"]=0
        if comparable:
            prefixlog.seek(0)
            prefixlog.truncate()
            prefix_ids=tok.encode(short,add_special_tokens=False)
            prefixguard([prompts[i//K]],[short],[prefix_ids+[ids[-1]]])
            data["guarded_eligible"]=int(json.loads(prefixlog.getvalue())["reason"]=="clean")
        for m in MODES:
            data[m+"_six"]=raw[m]([short])[0] if comparable else None
            data[m+"_gain"]=data[m]-data[m+"_six"] if comparable else None
        output.append(data)
    return output


def summarize(rows):
    groups=[[r for r in rows if r["group"]==g] for g in range(N)]
    if any([r["sample"] for r in group]!=list(range(K)) for group in groups):
        raise ValueError("Incorrect group sizes")
    eligible=[r for r in rows if r["eligible"]]
    report=dict(n=len(rows),eligible=len(eligible),underpowered=len(eligible)<8,
                guard_changes=sum(r["legacy_reason"]!=r["reason"] for r in rows),
                reasons=dict(Counter(r["reason"] for r in rows)),
                no_punct=sum(1-r["punct"] for r in rows),mean_tokens=mean(r["tokens"] for r in rows))
    def winners(group,m):
        best=max(r[m] for r in group)
        return [r for r in group if best-r[m]<=1e-6]
    top={m:[winners(g,m) for g in groups] for m in MODES}
    for m in MODES:
        gain=[r[m+"_gain"] for r in eligible]
        picks=top[m]
        report[m]=dict(longer_wins=sum(v>1e-6 for v in gain),mean_gain=mean(gain) if gain else None,
            advantage=add_diagnostics(groups,m),
            flat=sum(len(p)==K for p in picks),ties=sum(len(p)>1 for p in picks),
            changed=sum(a!=b for a,b in zip(picks,top["original"],strict=True)),
            top={key:mean(mean(r[key] for r in p) for p in picks)
                 for key in ("punct","bad","warning","ac","z","tokens")})
    return report


def run(root):
    prompts=verify(root)
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",local_files_only=True)
    out=[]
    report={}
    for s in SEEDS:
        rows=[json.loads(l) for l in (root/f"{s}.jsonl").read_text().splitlines()]
        values=score(tok,rows,prompts)
        report[s]=summarize(values)
        out.extend(dict(seed=s,**r) for r in values)
    result=json.dumps(report,allow_nan=False,indent=2)
    (root/"summary.json").write_text(result+"\n")
    with (root/"scores.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    run(cli.parse_args().root)
