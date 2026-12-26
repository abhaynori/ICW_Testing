"""Strict IFEval on saved matched checkpoints. Keep the archived adapters read-only."""
import argparse
from pathlib import Path
import json
import tempfile
from transformers import AutoTokenizer
from evaluate_hybrid_amr_timing import utility,CONTROL
from pilot_teacher_stop import read,sha
from stop_pilot_design import MODES
from utility_amr import archive
from hybrid_amr_timing import write


def verify_adapter(folder,expected,parent):
    adapter=folder/"adapter"
    if (sha(folder/"complete.json")!=expected or
        sha(adapter/"adapter_model.safetensors")!=read(folder/"complete.json")["adapter"] or
        read(adapter/"adapter_config.json")["base_model_name_or_path"]!=parent):
        raise ValueError("Checkpoint identity mismatch")
    return adapter


def stage(adapter,parent,dest):
    dest.mkdir()
    for name in ("adapter_config.json","adapter_model.safetensors"):
        (dest/name).symlink_to((adapter/name).resolve(strict=True))
    tok=AutoTokenizer.from_pretrained(parent,local_files_only=True)
    tok.save_pretrained(dest)
    restored=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    if (tok.get_vocab()!=restored.get_vocab() or tok.chat_template!=restored.chat_template
            or tok.all_special_ids!=restored.all_special_ids):
        raise ValueError("Staged tokenizer differs from parent")
    return dest


def assess(project,output,inputs,adapter,receipt):
    if Path.cwd().resolve()!=project.resolve():
        raise ValueError("Need the archived IFEval workspace")
    archive(project,42,"sft")
    output.mkdir(parents=True)
    dest=output/"evaluation"
    dest.mkdir()
    write(dest/"inputs.json",inputs)
    arm=CONTROL if adapter is None else "policy"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        checkpoint=None if adapter is None else stage(adapter,inputs["parent"],Path(tmp)/"policy")
        utility(output,arm,checkpoint=checkpoint,save_replies=True)
    results=read(dest/f"ifeval_{arm}.json")
    replies=read(dest/f"responses_{arm}.json")
    if len(replies)!=541 or {str(r["doc_id"]):r["passed"] for r in replies}!=results["hits"]:
        raise ValueError("Inconsistent response-level scores")
    metrics=dict(hits=sum(results["hits"].values()),accuracy=results["accuracy"],source=receipt,
                 files={p.name:sha(p) for p in dest.glob("*.json")})
    write(output/"complete.json",metrics)
    print(output,metrics,flush=True)


def previous(root,project,index):
    registry=read(root/"registry.json")
    seed,mode=[(str(s),m) for s in (42,137) for m in MODES][index]
    folder=project/"verified_stop_20261222_v1"/seed/mode
    parent=read(root/"design.json")["parent"]
    source=registry[seed][mode]
    adapter=verify_adapter(folder,source,parent)
    inputs=read(project/"matched_amr_20261221_v2"/seed/"evaluation/inputs.json")
    assess(project,root/seed/mode,dict(parent=parent,control=inputs["control"]),adapter,source)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("index",type=int,choices=range(4))
    a=p.parse_args()
    previous(a.root,a.project,a.index)
