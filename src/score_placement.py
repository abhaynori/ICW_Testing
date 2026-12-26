"""Verify downstream and utility receipts and calibrate joint flags per seed, step and domain."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

from evaluate_hybrid_amr_timing import calibrate
from matched_amr import exact_detector
from placement_robustness import CELLS, MILESTONES, DOMAINS, SEEDS, INPUTS, TOKENIZED, name, read, sha, SAMPLING


def utility(folder,pre):
    receipt=read(folder/"complete.json")
    dest=folder/"evaluation" if pre else folder
    for file,digest in receipt["files"].items():
        if sha(dest/file)!=digest:
            raise ValueError("Changed utility file")
    path,=dest.glob("ifeval_*.json")
    result=read(path)
    hits=result["hits"]
    if (set(hits)!=set(map(str,range(541))) or any(type(v)!=bool for v in hits.values())
            or sum(hits.values())!=receipt["hits"] or not math.isclose(sum(hits.values())/541,receipt["accuracy"])):
        raise ValueError("IFEval score mismatch")
    return receipt


def check_response(tok,row):
    ids=row["ids"]
    stop=row["stop_id"]
    if not 0<len(ids)<=1024 or row["text_tokens"]!=len(ids)-int(stop is not None):
        raise ValueError("Invalid generation length")
    if stop is None:
        if len(ids)!=1024:
            raise ValueError("Incomplete response")
    elif stop not in SAMPLING["eos_token_id"] or ids[-1]!=stop:
        raise ValueError("Wrong terminal token")
    if (set(ids[:row["text_tokens"]]).intersection(SAMPLING["eos_token_id"])
        or tok.decode(ids,skip_special_tokens=True).strip()!=row["response"]):
        raise ValueError("Unexpected stop or decoding error")


def summarize(scores,cut):
    return dict(flags=int((scores.min(axis=1)<-cut).sum()),ac05=int((scores[:,0]<.05).sum()),
                kgw05=int((scores[:,1]<.05).sum()))


def values(dest,info,tok,inputs,step,domain,part):
    f=dest/f"{step}_{domain}_{part}.json"
    if sha(f)!=info["files"][f.name]:
        raise ValueError("Broken trace receipt")
    rows=read(f)
    if len(rows)!=200 or [r["query"] for r in rows]!=inputs[part][domain]:
        raise ValueError("Prompt mismatch")
    result=[]
    for r in rows:
        check_response(tok,r)
        d=exact_detector(r["response"],tok)
        result.append((d["acrostic_p"],d["kgw_p"]))
    a=np.asarray(result,dtype=float)
    if not np.all((a>=0)&(a<=1)):
        raise ValueError("Invalid detector value")
    return a


def run(root,project):
    records=[]
    for seed in SEEDS:
        prior=project/"matched_amr_20261221_v2"/str(seed)/"evaluation/inputs.json"
        if sha(prior)!=INPUTS[seed]:
            raise ValueError("Changed held-out set")
        inputs=read(prior)
        tok=AutoTokenizer.from_pretrained(inputs["control"],local_files_only=True)
        base=root/str(seed)
        ref=read(base/"unmarked/complete.json")
        cuts={}
        for s,p,m in CELLS:
            if seed!=s:
                continue
            label=name(p,m)
            dest=base/label
            info=read(dest/"complete.json")
            if (info["initial"]!=ref["initial"] or info["initial"]==info["final"] or
                    info["tokenized"]!=TOKENIZED or info["code"]!=sha(root/"code.sha256") or
                    info["seed"]!=seed or tuple(info["steps"])!=MILESTONES):
                raise ValueError("Invalid attack identity")
            pre=(base/"clean_unmarked" if p is None else
                 project/"placement_utility_20261222_v1"/str(seed)/m if p=="rl" else
                 project/"amr_placement_20261222_v1/utility"/str(seed)/p/m)
            before,after=utility(pre,True),utility(dest/"post",False)
            if before["source"]!=info["source"] or after["receipt"]!=sha(dest/"complete.json"):
                raise ValueError("Pre/post checkpoint mismatch")
            for step in MILESTONES:
                for d in DOMAINS:
                    if p is None:
                        a=values(dest,info,tok,inputs,step,d,"calibration")
                        cut=calibrate(-a.min(axis=1),.05)
                        c=summarize(a,cut)["flags"]
                        if c>10:
                            raise ValueError("FPR exceeds calibration bound")
                        cuts[step,d]=(cut,c)
                    cut,c=cuts[step,d]
                    v=values(dest,info,tok,inputs,step,d,"evaluation")
                    result=summarize(v,cut)
                    records.append(dict(seed=seed,placement=p or "unmarked",reward=m or "none",
                        step=step,domain=d,strict_min_p_below=-cut,calibration_flags=c,
                        n=200,**result,ifeval_before=before["hits"],ifeval_after=after["hits"]))
            print("Scored",seed,label,flush=True)
    if len(records)!=270:
        raise ValueError("Incomplete comparison")
    with (root/"results.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    run(a.root,a.project)
