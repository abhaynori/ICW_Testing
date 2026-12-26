"""Identity and intervention checks before evaluating a saved timing arm."""
from pathlib import Path
import argparse

from placement_train import NEW, audit, check_rl, lines, source_paths
from placement_utility import assess, verify_adapter
from stop_pilot_design import MODES, banks, SEEDS, read, sha
from transformers import AutoTokenizer


def validated(root,project,seed,placement,mode):
    meta=read(root/"design.json")
    source,previous=source_paths(project,seed)
    key=str(seed)
    if sha(source/"complete.json")!=meta["checkpoints"]["adapters"][key]["receipt"]:
        raise ValueError("Student source mismatch")
    new=root/key/placement
    boundary=source if placement in ("neither","rl") else new/"sft"
    if sha(boundary/"updates.jsonl")!=read(boundary/"complete.json")["updates"]:
        raise ValueError("Bad SFT log")
    audit(lines(boundary/"updates.jsonl"),placement,"sft")
    if placement=="rl":
        new=previous
        ref=read(root/"registry.json")[key][mode]
    else:
        ref=read(new/"complete.json")[mode]
    folder=new/mode
    adapter=verify_adapter(folder,ref,meta["parent"])
    info=read(folder/"complete.json")
    if (info["start"]!=read(boundary/"complete.json")["final"] or info["seed"]!=seed
            or info["design"]!=sha(root/"design.json") or info["mode"]!=mode
            or info["final"]==info["start"] or set(info["files"])!={"rollouts.jsonl","updates.jsonl","evaluation.jsonl"}
            or any(sha(folder/k)!=v for k,v in info["files"].items())):
        raise ValueError("Mismatched policy lineage or logs")
    if placement!="rl" and (info["placement"]!=placement or info["source"]!=sha(boundary/"complete.json")
                          or info["code"]!=sha(root/"code.sha256")):
        raise ValueError("Incorrect AMR placement identity")
    tok=AutoTokenizer.from_pretrained(meta["parent"],local_files_only=True)
    train,_=banks(tok,meta,seed)
    rows=check_rl(folder,mode,train,placement)
    if sum(r.get("stop_at",0)>0 for r in rows)!=info["stop_count"]:
        raise ValueError("Incorrect number of stop labels")
    return adapter,ref


def main(root,project,index):
    seed=SEEDS[(index//2)%2]
    placement=NEW[index//4]
    mode=MODES[index%2]
    adapter,ref=validated(root,project,seed,placement,mode)
    inputs=read(project/"matched_amr_20261221_v2"/str(seed)/"evaluation/inputs.json")
    dest=root/"utility"/str(seed)/placement/mode
    assess(project,dest,dict(parent=read(root/"design.json")["parent"],control=inputs["control"]),adapter,ref)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("index",type=int,choices=range(12))
    a=p.parse_args()
    main(a.root,a.project,a.index)
