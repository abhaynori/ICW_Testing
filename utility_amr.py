"""Screen saved AMR updates for utility, then test long-update detection."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys

from olmo_paired_pilot import KEY, digest, measure, read, write


PROTOCOL = Path(__file__).with_name("utility_amr_protocol.json")
BASE = "Qwen/Qwen2.5-7B-Instruct"
BASE_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
ARMS = ("unwatermarked", "undefended", "amr", "scaled")
IFEVAL_METRIC = "prompt_level_strict_acc"


def document_hash(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def archive(project, seed, arm):
    tag = "hyb" if seed == 42 else "hyb_s1"
    directory = project / "utility_results" / f"samecfg_{tag}_{arm}"
    file, = sorted(directory.rglob("samples_ifeval_*.jsonl"))
    result, = sorted(directory.rglob("results_*.json"))
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    metric = read(result)["results"]["ifeval"][f"{IFEVAL_METRIC},none"]
    items = {row["doc_id"]: dict(doc=document_hash(row["doc"]), hit=bool(row[IFEVAL_METRIC]))
             for row in rows}
    if (len(rows) != 541 or set(items) != set(range(541))
            or len({v["doc"] for v in items.values()}) != len(items)
            or not math.isclose(sum(v["hit"] for v in items.values()) / 541, metric)):
        raise ValueError(f"Unexpected archived IFEval samples {file}")
    return items


def prepare(root, project):
    from finetune_robustness import load_eval_queries
    from huggingface_hub import snapshot_download
    from importlib.metadata import version
    from sft_train import load_sft_pairs

    protocol = read(PROTOCOL)
    if version("lm-eval") != "0.4.11":
        raise ValueError("The utility screen requires the verified lm-evaluation-harness version")
    source = snapshot_download(BASE, revision=BASE_REVISION, local_files_only=True)
    models, histories = {}, {}
    for seed, name in ((42, "hybrid_runs"), (1, "hybrid_runs_s1")):
        parent = (project / name / "sft/final_model").resolve(strict=True)
        defense = project / name / "amr"
        last = json.loads((defense / "tar_train_log.jsonl").read_text().splitlines()[-1])
        if last["outer_step"] != 150:
            raise ValueError(f"Unexpected final AMR checkpoint for seed {seed}")
        adapter = defense / "adapter_step150"
        config = read(adapter / "adapter_config.json")
        if ((project / config["base_model_name_or_path"]).resolve(strict=True) != parent
                or config["r"] != 32 or config["lora_alpha"] != 64
                or config["bias"] != "none" or config.get("use_dora") or config.get("use_rslora")
                or config.get("rank_pattern") or config.get("alpha_pattern")):
            raise ValueError(f"Adapter is not the recorded AMR update for seed {seed}")
        models[seed] = dict(undefended=str(parent), amr=str((defense / "final_model").resolve(strict=True)),
                            adapter=str(adapter), adapter_sha256=digest(adapter / "adapter_model.safetensors"),
                            adapter_config_sha256=digest(adapter / "adapter_config.json"),
                            unwatermarked=source, layers=read(parent / "config.json")["num_hidden_layers"])
        histories[seed] = {arm: archive(project, seed, old) for arm, old in (("undefended", "sft"), ("amr", "amr"))}
    doc_hashes = {idx: v["doc"] for idx, v in histories[42]["undefended"].items()}
    if any({idx: v["doc"] for idx, v in rows.items()} != doc_hashes
           for history in histories.values() for rows in history.values()):
        raise ValueError("The reference models were scored on different IFEval prompts")
    order = sorted(doc_hashes)
    random.Random(protocol["utility"]["selection_seed"]).shuffle(order)
    n = protocol["utility"]["selection_n"]
    splits = dict(selection=sorted(order[:n]), heldout=sorted(order[n:]))
    attack = load_sft_pairs("alpaca", "test", 2000)
    if len(attack) != 2000:
        raise ValueError("Incomplete Alpaca update")
    write(root / "attack.json", attack)
    excluded = {r["query"].strip() for r in attack}
    prompts = {split: {} for split in ("evaluation", "calibration")}
    count = protocol["verification"]["prompts_per_split"]
    for domain in protocol["verification"]["domains"]:
        candidates = list(dict.fromkeys(q.strip() for q in load_eval_queries(domain, 2 * count + 300)
                                        if q.strip() and q.strip() not in excluded))
        if len(candidates) < 2 * count:
            raise ValueError(f"Cannot build disjoint {domain} control and evaluation prompts")
        prompts["evaluation"][domain], prompts["calibration"][domain] = candidates[:count], candidates[count:2*count]
        excluded.update(candidates[:2*count])
    write(root / "inputs.json", dict(models=models, histories=histories, docs=doc_hashes, splits=splits,
                                    prompts=prompts, attack_sha256=digest(root / "attack.json"),
                                    protocol_sha256=digest(PROTOCOL)))
    print("Verified both final AMR adapters and froze disjoint selection, validation, and verifier prompts")


def scaled_state(state, layer_count, scales):
    import torch

    weight = re.compile(r"\.layers\.(\d+)\..*\.lora_([AB])\.weight$")
    if (not state or any(weight.search(k) is None or not torch.isfinite(t).all()
                         for k, t in state.items())):
        raise ValueError("Expected finite Qwen linear LoRA A/B tensors")
    if len(state) != layer_count * 7 * 2:
        raise ValueError("AMR adapter has an unexpected number of Qwen projections")
    output = {}
    for name, value in state.items():
        layer, part = weight.search(name).groups()
        other = name.replace(f".lora_{part}.", f".lora_{'B' if part == 'A' else 'A'}.")
        if value.ndim != 2 or int(layer) >= layer_count or other not in state:
            raise ValueError(f"Bad LoRA pair {name}")
        if part == "B":
            if value.shape[1] != state[other].shape[0] or value.shape[1] != 32:
                raise ValueError(f"Invalid rank in {name}")
            scale = scales["upper" if int(layer) >= math.ceil(2 * layer_count / 3) else "lower"]
            value = (value.float() * scale).to(value.dtype)
        output[name] = value.contiguous()
    return output


def materialize(root, inputs, seed, candidate):
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    config = inputs["models"][str(seed)]
    source = Path(config["adapter"])
    adapter_file = source / "adapter_model.safetensors"
    adapter_config = source / "adapter_config.json"
    if digest(adapter_file) != config["adapter_sha256"] or digest(adapter_config) != config["adapter_config_sha256"]:
        raise ValueError("The source adapter changed")
    settings = read(PROTOCOL)["candidates"][candidate]
    dest = root / f"seed{seed}_{candidate}"
    temporary = dest.with_suffix(".partial")
    if dest.exists() or temporary.exists():
        raise ValueError(f"Adapter output already exists: {dest}")
    temporary.mkdir()
    contents = scaled_state(load_file(adapter_file), config["layers"], settings)
    save_file(contents, temporary / "adapter_model.safetensors", metadata={"format": "pt"})
    options = read(adapter_config)
    options["base_model_name_or_path"] = config["undefended"]
    write(temporary / "adapter_config.json", options)
    tokenizer = AutoTokenizer.from_pretrained(config["undefended"], local_files_only=True)
    tokenizer.save_pretrained(temporary)
    temporary.rename(dest)
    print(f"Saved {candidate} for seed {seed}; layer scales {settings}", flush=True)


def utility(root, inputs, seed, candidate, split, *, merged_model=None):
    import lm_eval
    import torch
    from lm_eval.models.huggingface import HFLM
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    requested = inputs["splits"]["selection" if split == "smoke" else split]
    if split == "smoke":
        requested = requested[:4]
    base = inputs["models"][str(seed)]["undefended"]
    adapter = root / f"seed{seed}_{candidate}"
    source = merged_model if merged_model is not None else adapter
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(merged_model if merged_model is not None else base,
                                                local_files_only=True, torch_dtype=torch.bfloat16,
                                                device_map={"": 0})
    if merged_model is None:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.eval()
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)
    results = lm_eval.simple_evaluate(model=lm, tasks=["ifeval"], num_fewshot=0,
                                      apply_chat_template=True, samples={"ifeval": requested},
                                      batch_size=8, log_samples=True, bootstrap_iters=0)
    lookup = {inputs["docs"][str(i)]: str(i) for i in requested}
    rows = results["samples"]["ifeval"]
    if len(rows) != len(requested) or {document_hash(row["doc"]) for row in rows} != set(lookup):
        raise ValueError("IFEval ran a different selection or holdout sample set")
    hits = {lookup[document_hash(row["doc"])]: bool(row[IFEVAL_METRIC]) for row in rows}
    accuracy = sum(hits.values()) / len(requested)
    if not math.isclose(accuracy, results["results"]["ifeval"][f"{IFEVAL_METRIC},none"]):
        raise ValueError("IFEval per-sample and aggregate metrics differ")
    write(root / f"ifeval_{split}_{seed}_{candidate}.json", dict(seed=seed,candidate=candidate,split=split,
          accuracy=accuracy,hits=hits, input_sha256=digest(root / "inputs.json")))


def utility_check(root, inputs, seed, candidate, split):
    result = read(root / f"ifeval_{split}_{seed}_{candidate}.json")
    ids = [str(i) for i in inputs["splits"][split]]
    if (result["input_sha256"] != digest(root / "inputs.json") or set(result["hits"]) != set(ids)):
        raise ValueError("Mismatched IFEval result")
    reference = {role: sum(inputs["histories"][str(seed)][role][i]["hit"] for i in ids)/len(ids)
                 for role in ("undefended", "amr")}
    observed = sum(result["hits"].values()) / len(ids)
    thresholds = read(PROTOCOL)["utility"]
    passed = (observed >= thresholds["min_accuracy"]
              and reference["undefended"]-observed <= thresholds["max_drop_vs_undefended"])
    return dict(passed=passed, candidate=candidate, scale_ifeval=observed, **reference)


def choose(root, inputs):
    diagnostics = [utility_check(root, inputs, 42, c, "selection") for c in read(PROTOCOL)["candidates"]]
    winner = next((r["candidate"] for r in diagnostics if r["passed"]), None)
    write(root / "selection.json", dict(candidate=winner, diagnostics=diagnostics))
    if winner is None:
        raise ValueError("No prespecified recipe reached the IFEval selection floor")
    materialize(root, inputs, 1, winner)
    print(f"Selected {winner}; confirmation uses held-out IFEval prompts")


def chosen(root):
    recipe = read(root / "selection.json")["candidate"]
    if recipe not in read(PROTOCOL)["candidates"]:
        raise ValueError("No verified utility candidate")
    return recipe


def qualify(root, inputs):
    candidate = chosen(root)
    metrics = {seed:utility_check(root, inputs, seed, candidate, "heldout") for seed in (42,1)}
    passed = all(r["passed"] for r in metrics.values())
    write(root / "qualification.json", dict(passed=passed, candidate=candidate, seeds=metrics))
    print(f"Held-out utility qualification {metrics}")
    if not passed:
        raise ValueError("The chosen recipe did not meet the held-out IFEval floor in both seeds")


def prepare_depth(root, previous):
    inputs = read(previous / "inputs.json")
    prior_gate = read(previous / "qualification.json")
    candidate = chosen(previous)
    if inputs["protocol_sha256"] != digest(PROTOCOL) or candidate != "attenuate_upper":
        raise ValueError("Expected the frozen layer-attenuation screen")
    metrics = {str(seed): utility_check(previous, inputs, seed, candidate, "heldout")
               for seed in (42, 1)}
    if (prior_gate != dict(passed=False, candidate=candidate, seeds=metrics)
            or any(r["scale_ifeval"] - r["amr"] < 0.10 for r in metrics.values())):
        raise ValueError("The prior utility result does not support this diagnostic")

    corpus = previous / "attack.json"
    if digest(corpus) != inputs["attack_sha256"]:
        raise ValueError("The screened attack corpus changed")
    thresholds = read(previous.parents[1] / "kgw_runs/thresholds.json")["tau"]
    if set(thresholds) != {"eli5", "alpaca", "gsm8k"} or not all(0 < t <= 0.05 for t in thresholds.values()):
        raise ValueError("Invalid main-paper KGW thresholds")
    shutil.copyfile(corpus, root / "attack.json")
    for seed in (42, 1):
        name = f"seed{seed}_{candidate}"
        copied = root / name
        shutil.copytree(previous / name, copied)
        inputs["models"][str(seed)]["scaled_sha256"] = digest(copied / "adapter_model.safetensors")
        inputs["models"][str(seed)]["scaled_config_sha256"] = digest(copied / "adapter_config.json")

    inputs["depth_diagnostic"] = dict(previous_inputs_sha256=digest(previous / "inputs.json"),
                                     previous_gate_sha256=digest(previous / "qualification.json"),
                                     primary_step=1000, prior_utility=metrics, kgw_cutoffs=thresholds)
    write(root / "inputs.json", inputs)
    for name in ("selection.json", "qualification.json"):
        shutil.copyfile(previous / name, root / name)
    print("Prepared an exploratory depth diagnostic. The previous utility gate remains failed.")


def attack(root, inputs, seed, arm):
    import finetune_robustness as training
    import torch

    gate = read(root / "qualification.json")
    path = root / "attack.json"
    diagnostic = inputs.get("depth_diagnostic")
    if (not gate["passed"] and diagnostic is None) or digest(path) != inputs["attack_sha256"]:
        raise ValueError("A successful utility check and the frozen Alpaca update are required")
    if diagnostic and digest(root / "qualification.json") != diagnostic["previous_gate_sha256"]:
        # The copied source is byte-for-byte, including its JSON formatting.
        raise ValueError("The previous utility gate has changed")
    if seed == 1 and not read(root / "durability_42.json")["qualifies"]:
        raise ValueError("Seed 42 must pass before starting the confirmation")
    protocol = read(PROTOCOL)
    queries = {d:list(v) for d,v in inputs["prompts"]["evaluation"].items()}
    if arm == "unwatermarked":
        for domain, q in queries.items():
            q.extend(inputs["prompts"]["calibration"][domain])
    training.EVAL_STEPS = protocol["update"]["steps"]
    destination = root / f"attack_{seed}_{arm}"
    destination.mkdir()
    model = root / f"seed{seed}_{chosen(root)}" if arm == "scaled" else inputs["models"][str(seed)][arm]
    if diagnostic and arm == "scaled":
        archived = inputs["models"][str(seed)]
        if (digest(model / "adapter_model.safetensors") != archived["scaled_sha256"]
                or digest(model / "adapter_config.json") != archived["scaled_config_sha256"]):
            raise ValueError("The archived attenuated adapter has changed")

    def fixed_queries(domain, count):
        if len(queries[domain]) != count:
            raise ValueError("Mismatched evaluation count in the update callback")
        return queries[domain]

    class Evaluation(training.WatermarkEvalCallback):
        def _run_eval(self, step):
            rng = random.getstate()
            try:
                with torch.random.fork_rng():
                    for i,(domain,prompts) in enumerate(queries.items()):
                        torch.manual_seed(81004 + 7*step+i)
                        _, texts = training.score_queries(self.model, self.tokenizer, prompts,
                                                           return_texts=True, **self.gen_kwargs)
                        write(destination / f"step{step}_{domain}.json",
                              [dict(query=q,response=r) for q,r in zip(prompts,texts,strict=True)])
            finally:
                random.setstate(rng)
            print(f"Saved natural-stop {arm} traces at step {step}",flush=True)

    training.load_eval_queries = fixed_queries
    training.WatermarkEvalCallback = Evaluation
    sys.argv = ["finetune_robustness.py","--grpo-model",str(model),"--skip-base","--attack-data",str(path),
                "--finetune-dataset","alpaca","--finetune-samples","2000","--method","acrostics",
                "--max-steps","1000","--lora-rank","16","--learning-rate","2e-5","--batch-size","4",
                "--gen-batch","8","--min-new-tokens","0","--max-new-tokens","512",
                "--eval-samples",str(len(queries["eli5"])),"--seed",str(seed),"--output-dir",str(destination)]
    training.main(summarize_results=False)
    for step in training.EVAL_STEPS:
        for domain,prompts in queries.items():
            rows = read(destination / f"step{step}_{domain}.json")
            if [row["query"] for row in rows] != prompts:
                raise ValueError(f"Incomplete post-update trace {step}/{domain}")
    write(destination / "complete.json", dict(input_sha256=digest(root / "inputs.json"), seed=seed, arm=arm))


def matched_tpr(control, positive, alpha):
    import numpy as np

    count = control.shape[-1]
    index = count - 1 - math.floor(alpha * count)
    cutoff = np.partition(control,index,axis=-1)[...,index,None]
    above = (control > cutoff).sum(axis=-1)
    equal = (control == cutoff).sum(axis=-1)
    weight = (alpha*count - above) / equal
    return ((positive > cutoff).sum(axis=-1) + weight*(positive == cutoff).sum(axis=-1)) / positive.shape[-1]


def score(root, inputs, seed):
    import numpy as np
    from transformers import AutoTokenizer

    protocol = read(PROTOCOL)
    cfg = protocol["verification"]
    tok = AutoTokenizer.from_pretrained(inputs["models"][str(seed)]["unwatermarked"], local_files_only=True)
    for arm in ARMS:
        complete = read(root / f"attack_{seed}_{arm}/complete.json")
        if complete != dict(input_sha256=digest(root / "inputs.json"), seed=seed, arm=arm):
            raise ValueError("Missing or inconsistent completed update")
    output = {}
    n = cfg["prompts_per_split"]
    diagnostic = inputs.get("depth_diagnostic")
    if diagnostic and n != 200:
        raise ValueError("The paper decision uses 200 evaluation replies per domain")
    alpha = cfg["false_positive_rate"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    for step in protocol["update"]["steps"]:
        steps = {}
        for domain in cfg["domains"]:
            values = {}
            paper_flags = {}
            for arm in ARMS:
                rows = read(root / f"attack_{seed}_{arm}/step{step}_{domain}.json")
                prompts = list(inputs["prompts"]["evaluation"][domain])
                if arm=="unwatermarked":
                    prompts += inputs["prompts"]["calibration"][domain]
                if [r["query"] for r in rows] != prompts:
                    raise ValueError("Evaluation responses are not aligned across arms")
                stats=[measure(r["response"],tok) for r in rows]
                values[arm]=np.asarray([-min(x["acrostic_p"],x["kgw_p"]) for x in stats])
                if diagnostic:
                    paper_flags[arm] = dict(
                        acrostic=sum(x["acrostic_p"] < 0.05 for x in stats[:n]),
                        kgw=sum(x["kgw_p"] < diagnostic["kgw_cutoffs"][domain] for x in stats[:n]),
                    )
            control = values["unwatermarked"][:n]
            calibration = values["unwatermarked"][n:]
            threshold=np.sort(calibration)[-1-math.floor(alpha*len(calibration))]
            sensitivity={arm:float(matched_tpr(control,values[arm],alpha)) for arm in ARMS[1:]}
            indices=rng.integers(n,size=(cfg["bootstrap_draws"],n))
            difference=(matched_tpr(control[indices],values["scaled"][indices],alpha)
                        - matched_tpr(control[indices],values["undefended"][indices],alpha))
            tail=(1-cfg["interval_level"])/2
            interval=np.quantile(difference,[tail,1-tail]).tolist()
            gain=sensitivity["scaled"]-sensitivity["undefended"]
            passed=sensitivity["scaled"]>=cfg["min_sensitivity"] and gain>=cfg["min_gain_vs_undefended"] and interval[0]>0
            steps[domain]=dict(passed=passed,sensitivity=sensitivity,gain=gain,paired_interval=interval,
                heldout_fpr=float((control>threshold).mean()),
                heldout_sensitivity={arm:float((values[arm]>threshold).mean()) for arm in ARMS[1:]})
            if diagnostic:
                steps[domain]["paper_flags_of_200"] = paper_flags
        output[step]=steps
    primary = diagnostic["primary_step"] if diagnostic else protocol["update"]["primary_step"]
    domains=[d for d,r in output[primary].items() if r["passed"]]
    if diagnostic:
        domains = [d for d in domains if max(output[primary][d]["paper_flags_of_200"]["scaled"].values()) >= 24]
    write(root / f"durability_{seed}.json",dict(qualifies=bool(domains),passing_domains=domains,outcomes=output))
    print(f"Seed {seed} step-{primary} passing domains: {domains}",flush=True)
    if not domains and seed==42:
        raise ValueError("The selected checkpoint missed the frozen first-seed durability gate")


def decision(root):
    inputs = read(root / "inputs.json")
    diagnostic = inputs.get("depth_diagnostic")
    primary = diagnostic["primary_step"] if diagnostic else read(PROTOCOL)["update"]["primary_step"]
    first, second = (read(root/f"durability_{seed}.json") for seed in (42,1))
    overlap = sorted(set(first["passing_domains"]) & set(second["passing_domains"]))
    if diagnostic:
        write(root / "depth_diagnostic_result.json",
              dict(passing_durability=bool(overlap), domains=overlap, step=primary,
                   prior_utility_gate_passed=False, prior_utility=diagnostic["prior_utility"],
                   seed42=first, seed1=second))
    else:
        write(root/"utility_amr_result.json",dict(confirmed=bool(overlap),domains=overlap,seed42=first,seed1=second))
    print(f"Passing durability in both seeds at step {primary}: {overlap}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","prepare-depth","materialize","utility","choose","qualify","attack","score","decision"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--project",type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--seed",type=int,choices=(42,1))
    parser.add_argument("--candidate")
    parser.add_argument("--split",choices=("smoke","selection","heldout"))
    parser.add_argument("--arm",choices=ARMS)
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare(args.root,args.project)
        return
    if args.stage == "prepare-depth":
        if args.previous is None:
            parser.error("prepare-depth requires --previous")
        prepare_depth(args.root, args.previous)
        return
    inputs=read(args.root / "inputs.json")
    if inputs["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("The experimental protocol changed")
    if args.stage=="materialize":
        materialize(args.root,inputs,args.seed,args.candidate)
    elif args.stage=="utility":
        utility(args.root,inputs,args.seed,args.candidate or chosen(args.root),args.split)
    elif args.stage=="choose":
        choose(args.root,inputs)
    elif args.stage=="qualify":
        qualify(args.root,inputs)
    elif args.stage=="attack":
        attack(args.root,inputs,args.seed,args.arm)
    elif args.stage=="score":
        score(args.root,inputs,args.seed)
    elif args.stage=="decision":
        decision(args.root)


if __name__=="__main__":
    import os

    os.environ["ICW_ACROSTICS_MODE"]="fixed"
    os.environ["ICW_ACROSTICS_SECRET_SEQUENCE"]=KEY
    main()
