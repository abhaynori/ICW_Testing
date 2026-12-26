"""Paired acrostic and KGW decay on an undefended OLMo hybrid."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys


DOMAINS = ("eli5", "alpaca", "gsm8k")
BASE = "allenai/OLMo-2-1124-7B-Instruct"
BASE_REVISION = "470b1fba1ae01581f270116362ee4aa1b97f4c84"
KEY = "SECRET"
STEPS = (0, 50, 100, 250)
ALPHA = 0.05
GEN = dict(gen_batch=8, max_new_tokens=512, min_new_tokens=256, temperature=0.7, top_p=0.9)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(run, smoke, seed):
    from finetune_robustness import load_eval_queries
    from huggingface_hub import snapshot_download
    from main import get_base_system_prompt, secret_sequence, sent_tokenize
    from sft_train import load_sft_pairs
    from transformers import AutoConfig, AutoTokenizer

    base = snapshot_download(BASE, revision=BASE_REVISION, local_files_only=True)
    parent = str(Path("family_runs/olmo/frpo/final_model").resolve(strict=True))
    if not list(Path(parent).glob("*.safetensors")) and not list(Path(parent).glob("pytorch_model*.bin")):
        raise ValueError("The published OLMo acrostic parent has no full model weights")
    configs = [AutoConfig.from_pretrained(path) for path in (base, parent)]
    for field in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers"):
        if getattr(configs[0], field) != getattr(configs[1], field):
            raise ValueError(f"OLMo base and parent differ in {field}")
    tokenizers = [AutoTokenizer.from_pretrained(path) for path in (base, parent)]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab() or tokenizers[0].chat_template != tokenizers[1].chat_template:
        raise ValueError("OLMo base and parent must share the vocabulary and chat template")
    chat = [{"role": "system", "content": get_base_system_prompt()}, {"role": "user", "content": "Test"}]
    tokenizers[1].apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    if secret_sequence != KEY or sent_tokenize("One sentence. Another sentence.") != ["One sentence.", "Another sentence."]:
        raise ValueError("The six-letter acrostic key or sentence tokenizer is misconfigured")

    n_eval, n_cal, n_gate, n_attack, n_teacher = (4, 24, 4, 64, 16) if smoke else (200, 400, 50, 2000, 3000)
    attack = load_sft_pairs("alpaca", "test", n_attack)
    if len(attack) != n_attack:
        raise ValueError(f"Expected {n_attack} Alpaca attack pairs, got {len(attack)}")
    attack_queries = {row["query"] for row in attack}
    inputs = {"base": base, "parent": parent, "seed": seed, "smoke": smoke, "teacher_n": n_teacher,
              "attack_n": n_attack, "eval": {}, "calibration": {}, "gate": {}}
    for domain in DOMAINS:
        prompts = load_eval_queries(domain, n_eval + n_cal + n_gate + 60)
        evaluation = prompts[:n_eval]
        if len(set(evaluation)) != n_eval or set(evaluation) & attack_queries:
            raise ValueError(f"{domain} evaluation prompts repeat or overlap the attack data")
        excluded = set(evaluation) | attack_queries
        heldout = [q for q in dict.fromkeys(prompts[n_eval:]) if q not in excluded]
        if len(heldout) < n_cal + n_gate:
            raise ValueError(f"Not enough disjoint {domain} calibration and gate prompts")
        inputs["eval"][domain] = evaluation
        inputs["calibration"][domain] = heldout[:n_cal]
        inputs["gate"][domain] = heldout[n_cal:n_cal + n_gate]

    excluded_teacher = attack_queries | {q for split in ("eval", "calibration", "gate")
                                         for queries in inputs[split].values() for q in queries}
    for domain in DOMAINS:
        teacher = load_sft_pairs(domain, "train", n_teacher)
        if len(teacher) != n_teacher or any(row["query"] in excluded_teacher for row in teacher):
            raise ValueError(f"{domain} teacher dataset is short or overlaps the validation or attack prompts")
    write(run / "attack.json", attack)
    inputs["attack_sha256"] = digest(run / "attack.json")
    write(run / "inputs.json", inputs)
    print(f"Prepared OLMo model paths, {n_attack} attack rows and {n_eval}/{n_cal}/{n_gate} prompts per domain")


def measure(text, tokenizer):
    import kgw
    from main import _paper_first_letters, acrostics_detector, sanitize_generated_text, sent_tokenize

    clean = sanitize_generated_text(text)
    # The existing acrostic detector samples permutations. Make rescoring reproducible
    # and give identical text the same score without touching the sampling RNG.
    state = random.getstate()
    try:
        random.seed(clean)
        acrostic_p = float(acrostics_detector(clean, KEY))
    finally:
        random.setstate(state)
    initials = _paper_first_letters(sent_tokenize(clean)).upper()
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    z, kgw_p, n = kgw.detect_ids(ids)
    green = kgw.GAMMA + z * math.sqrt(kgw.GAMMA * (1 - kgw.GAMMA) / n) if n >= kgw._MIN_TOKENS else None
    return dict(acrostic_p=acrostic_p, kgw_p=kgw_p, kgw_z=z, unique_pairs=n,
                green_fraction=green, tokens=len(ids), initials=initials,
                key_match=sum(a == b for a, b in zip(initials, KEY)) / len(KEY))


def generate_scores(path, prompts, seed):
    import torch
    from finetune_robustness import score_queries
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto").eval()
    torch.manual_seed(seed)
    result = {}
    for domain, queries in prompts.items():
        _, texts = score_queries(model, tokenizer, queries, return_texts=True, **GEN)
        if len(texts) != len(queries) or any(not text.strip() for text in texts):
            raise ValueError(f"Missing or empty {domain} responses")
        result[domain] = [dict(query=q, response=t, **measure(t, tokenizer))
                          for q, t in zip(queries, texts, strict=True)]
    return result


def calibrate(run, inputs):
    scores = generate_scores(inputs["base"], inputs["calibration"], 194)
    write(run / "calibration.json", scores)
    cutoffs = {}
    for domain, rows in scores.items():
        p = sorted(row["kgw_p"] for row in rows)
        cutoffs[domain] = min(ALPHA, p[math.floor(ALPHA * len(p))])
    write(run / "thresholds.json", {"tau": cutoffs, "alpha": ALPHA})
    print(f"Calibrated OLMo KGW thresholds: {cutoffs}")


def run_script(name, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(name)), *map(str, args)], check=True)


def teacher(run, inputs, domain):
    destination = run / f"teacher_{domain}.json"
    partial = destination.with_suffix(".partial")
    flags = ["--keep-all"] if inputs["smoke"] else []
    run_script("kgw_gen.py", "--model", inputs["parent"], "--dataset", domain, "--n", inputs["teacher_n"],
               "--out", partial, "--seed", inputs["seed"], "--also-acrostic", KEY,
               "--thresholds", run / "thresholds.json", *flags)
    output = read(partial)
    if output["metadata"]["n_candidates"] != inputs["teacher_n"] or not output["records"]:
        raise ValueError(f"Incomplete or empty {domain} teacher output")
    if not inputs["smoke"]:
        tau = read(run / "thresholds.json")["tau"][domain]
        if any(row["detector_score"] >= tau or row["acrostic_score"] >= ALPHA for row in output["records"]):
            raise ValueError(f"{domain} contains teacher responses that failed a detector")
    partial.rename(destination)


def distill(run, inputs):
    paths = [run / f"teacher_{domain}.json" for domain in DOMAINS]
    counts = [len(read(path)["records"]) for path in paths]
    print(f"Retained teacher data (ELI5/Alpaca/GSM8K): {counts}")
    run_script("kgw_sft.py", "--model", inputs["parent"], "--data", ",".join(map(str, paths)),
               "--out", run / "distill.partial", "--epochs", 0.1 if inputs["smoke"] else 2,
               "--lr", "1e-4", "--lora-rank", 64, "--batch-size", 4, "--grad-accum", 4,
               "--seed", inputs["seed"])
    (run / "distill.partial").rename(run / "distill")


def gate(run, inputs):
    from scipy.stats import binom

    model = run / "distill/final_model"
    scores = generate_scores(model, inputs["gate"], 392)
    write(run / "gate.json", scores)
    cutoffs = read(run / "thresholds.json")["tau"]
    clean_control = read(run / "calibration.json")
    passes = []
    for domain, rows in scores.items():
        counts = [sum(row[metric] < threshold for row in rows)
                  for metric, threshold in (("acrostic_p", ALPHA), ("kgw_p", cutoffs[domain]))]
        rates = [max(ALPHA, sum(row[metric] < threshold for row in clean_control[domain]) / len(clean_control[domain]))
                 for metric, threshold in (("acrostic_p", ALPHA), ("kgw_p", cutoffs[domain]))]
        passes.append(all(binom.sf(count - 1, len(rows), rate) < 0.001 / 6
                          for count, rate in zip(counts, rates, strict=True)))
        print(f"Clean {domain}: {counts} flags of {len(rows)} (acrostic/KGW)")
    if not inputs["smoke"] and not any(passes):
        raise ValueError("The clean hybrid did not carry both signals detectably in any shared gate domain")
    (run / "gate.passed").touch()


def attack(run, inputs, arm, save_adapters=False):
    import finetune_robustness as training
    import torch

    if not (run / "gate.passed").is_file() or digest(run / "attack.json") != inputs["attack_sha256"]:
        raise ValueError("Clean gate is missing or the attack dataset was modified")
    for domain, expected in inputs["eval"].items():
        if training.load_eval_queries(domain, len(expected)) != expected:
            raise ValueError(f"{domain} attack evaluation prompts no longer match the frozen input")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("The pilot needs a CUDA GPU with BF16 support")
    model = inputs["base"] if arm == "base" else run / "distill/final_model"
    output = run / arm
    output.mkdir(exist_ok=False)
    training.EVAL_STEPS = [0, 3] if inputs["smoke"] else list(STEPS)
    if save_adapters:
        class SaveProbeAdapter(training.WatermarkEvalCallback):
            def _run_eval(self, step):
                super()._run_eval(step)
                destination = output / f"adapter-{step}"
                temporary = destination.with_suffix(".partial")
                self.model.save_pretrained(temporary, save_embedding_layers=False)
                if not (temporary / "adapter_model.safetensors").is_file():
                    raise ValueError(f"Missing saved LoRA adapter at step {step}")
                temporary.rename(destination)

        training.WatermarkEvalCallback = SaveProbeAdapter
    # Preserve the optimizer's 1,000-step schedule from the paper's long run.
    sys.argv = ["finetune_robustness.py", "--grpo-model", str(model), "--base-model", inputs["base"],
                "--skip-base", "--finetune-dataset", "alpaca", "--attack-data", str(run / "attack.json"),
                "--finetune-samples", str(inputs["attack_n"]), "--lora-rank", "16", "--learning-rate", "2e-5",
                "--batch-size", "4", "--max-steps", "1000", "--stop-after-step", str(training.EVAL_STEPS[-1]),
                "--eval-samples", str(len(inputs["eval"]["eli5"])), "--gen-batch", "8", "--max-new-tokens", "512",
                "--min-new-tokens", "256", "--temperature", "0.7", "--top-p", "0.9", "--seed", str(inputs["seed"]),
                "--save-traces", "--output-dir", str(output)]
    training.main()
    for step in training.EVAL_STEPS:
        for domain, prompts in inputs["eval"].items():
            load_trace(run, arm, step, domain, prompts)


def load_trace(run, arm, step, domain, prompts):
    rows = read(run / arm / "traces" / f"grpo_step{step}_{domain}.json")
    if [row["query"] for row in rows] != prompts or any(not row["response"].strip() for row in rows):
        raise ValueError(f"Missing or misaligned responses for {arm}, step {step}, {domain}")
    return rows


def score(run, inputs):
    import numpy as np
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(inputs["base"])
    tau = read(run / "thresholds.json")["tau"]
    steps = (0, 3) if inputs["smoke"] else STEPS
    rows, effects = [], []
    for domain, prompts in inputs["eval"].items():
        bootstrap = np.random.default_rng(963).integers(0, len(prompts), size=(2000, len(prompts)))
        for step in steps:
            data = {}
            for arm in ("base", "hybrid"):
                trace = load_trace(run, arm, step, domain, prompts)
                data[arm] = [measure(row["response"], tokenizer) for row in trace]
                rows.extend(dict(arm=arm, domain=domain, step=step, prompt_index=i, **row)
                            for i, row in enumerate(data[arm]))
            effect = dict(step=step, domain=domain, n=len(prompts))
            wins = []
            for metric, threshold in (("acrostic_p", ALPHA), ("kgw_p", tau[domain])):
                base, hybrid = (np.array([row[metric] for row in data[arm]]) for arm in ("base", "hybrid"))
                effect[f"{metric}_fpr"] = float((base < threshold).mean())
                effect[f"{metric}_tpr"] = float((hybrid < threshold).mean())
                # Same-prompt probability that the hybrid scores stronger than the control.
                vals = (hybrid < base).astype(float) + 0.5 * (hybrid == base)
                effect[f"{metric}_paired_win"] = float(vals.mean())
                wins.append(vals)
            gap = wins[1] - wins[0]
            if step == 0:
                initial_gap = gap.copy()
            change = gap - initial_gap
            effect["kgw_advantage_change_from_step0"] = float(change.mean())
            effect["prompt_bootstrap_95"] = np.quantile(change[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
            effects.append(effect)
    write(run / "scores.json", rows)
    write(run / "paired_summary.json", effects)
    print(f"Verified {len(rows)} aligned response-score rows; summary saved to {run / 'paired_summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "calibrate", "teacher", "distill", "gate", "attack", "score"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--arm", choices=("base", "hybrid"))
    parser.add_argument("--save-adapters", action="store_true")
    args = parser.parse_args()
    os.environ["ICW_ACROSTICS_MODE"] = "fixed"
    os.environ["ICW_ACROSTICS_SECRET_SEQUENCE"] = KEY
    if args.stage == "prepare":
        prepare(args.run, args.smoke, args.seed)
    else:
        inputs = read(args.run / "inputs.json")
        extra = ()
        if args.stage == "teacher":
            if args.domain is None:
                parser.error("teacher needs --domain")
            extra = (args.domain,)
        if args.stage == "attack":
            if args.arm is None:
                parser.error("attack needs --arm")
            extra = (args.arm, args.save_adapters)
        globals()[args.stage](args.run, inputs, *extra)


if __name__ == "__main__":
    main()
