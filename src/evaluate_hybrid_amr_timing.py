"""Evaluate timing-pilot checkpoints on a held-out, natural-stop update."""

import argparse
from pathlib import Path
import random
import sys

import numpy as np

from check_hybrid_amr_timing import check
from hybrid_amr_timing import ARMS, DOMAINS, read, write
from olmo_paired_pilot import digest, measure
from utility_amr import BASE, BASE_REVISION


STEPS = (0, 100, 250)
N_PROMPTS = 200
ALPHA = 0.05
CONTROL = "unmarked"
EVAL_ARMS = (CONTROL, *ARMS)


def prepare(root):
    from finetune_robustness import load_eval_queries
    from huggingface_hub import snapshot_download
    from importlib.metadata import version
    from lm_eval.models.huggingface import HFLM
    from sft_train import load_sft_pairs
    from transformers import AutoTokenizer
    from utility_amr import archive

    check(root, "pilot")
    if version("lm-eval") != "0.4.11" or not callable(HFLM):
        raise ValueError("The pilot requires the archived IFEval harness")
    archive(Path.cwd(), 42, "sft")
    control = snapshot_download(BASE, revision=BASE_REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(control, local_files_only=True)
    measure("A short response. Another sentence.", tokenizer)
    print("Verified all four training runs, IFEval archive, tokenizer, and detector imports", flush=True)
    attack = load_sft_pairs("alpaca", "test", 2000)
    if len(attack) != 2000:
        raise ValueError("The held-out Alpaca update needs exactly 2,000 records")
    excluded = {row["query"].strip() for row in attack}
    calibration, evaluation = {}, {}
    for domain in DOMAINS:
        queries = dict.fromkeys(q.strip() for q in load_eval_queries(domain, 700) if q.strip())
        eligible = [q for q in queries if q not in excluded][:2 * N_PROMPTS]
        if len(eligible) != 2 * N_PROMPTS:
            raise ValueError(f"Insufficient distinct validation prompts in {domain}")
        evaluation[domain], calibration[domain] = eligible[:N_PROMPTS], eligible[N_PROMPTS:]
        excluded.update(eligible)
    e = root / "evaluation"
    e.mkdir()
    write(e / "attack.json", attack)
    write(e / "inputs.json", dict(control=control, calibration=calibration, evaluation=evaluation,
                                  attack_sha256=digest(e / "attack.json"), steps=STEPS, alpha=ALPHA))


def model_path(root, inputs, arm):
    return inputs["control"] if arm == CONTROL else str(root / f"pilot_{arm}" / "final_adapter")


def prompts(inputs, arm, domain):
    evaluated = inputs["evaluation"][domain]
    return evaluated + inputs["calibration"][domain] if arm == CONTROL else evaluated


def run_attack(root, arm, *, checkpoint=None, steps=STEPS, seed=42, cap=512):
    import finetune_robustness as training
    import torch

    dest = root / "evaluation"
    inputs = read(dest / "inputs.json")
    corpus = dest / "attack.json"
    if inputs["attack_sha256"] != digest(corpus) or inputs["steps"] != list(steps):
        raise ValueError("The frozen evaluation update changed")
    if checkpoint is None and arm != CONTROL:
        check(root, "pilot")
    source = checkpoint if checkpoint is not None else model_path(root, inputs, arm)
    output = dest / arm
    output.mkdir()

    def fixed_queries(domain, count):
        queries = prompts(inputs, arm, domain)
        if len(queries) != count:
            raise ValueError("The trainer requested an incorrect number of verifier prompts")
        return queries

    class NaturalStopEvaluation(training.WatermarkEvalCallback):
        def _run_eval(self, step):
            state = random.getstate()
            try:
                with torch.random.fork_rng():
                    for index, domain in enumerate(DOMAINS):
                        queries = prompts(inputs, arm, domain)
                        torch.manual_seed(81004 + 7 * step + index)
                        _, replies = training.score_queries(self.model, self.tokenizer, queries,
                                                           return_texts=True, **self.gen_kwargs)
                        write(output / f"step{step}_{domain}.json",
                              [dict(query=q, response=r) for q, r in zip(queries, replies, strict=True)])
            finally:
                random.setstate(state)

    training.load_eval_queries = fixed_queries
    training.WatermarkEvalCallback = NaturalStopEvaluation
    training.EVAL_STEPS = list(steps)
    sys.argv = ["finetune_robustness.py", "--grpo-model", str(source), "--skip-base",
                "--attack-data", str(corpus), "--finetune-dataset", "alpaca", "--finetune-samples", "2000",
                "--max-steps", "1000", "--stop-after-step", str(steps[-1]), "--lora-rank", "16",
                "--learning-rate", "2e-5", "--batch-size", "4", "--gen-batch", "8", "--seed", str(seed),
                "--min-new-tokens", "0", "--max-new-tokens", str(cap), "--eval-samples",
                str(len(prompts(inputs, arm, DOMAINS[0]))), "--output-dir", str(output)]
    training.main(summarize_results=False)
    for step in steps:
        for domain in DOMAINS:
            load_responses(dest, inputs, arm, step, domain)
    write(output / "complete.json", dict(inputs_sha256=digest(dest / "inputs.json"), arm=arm))


def load_responses(dest, inputs, arm, step, domain):
    records = read(dest / arm / f"step{step}_{domain}.json")
    if [record["query"] for record in records] != prompts(inputs, arm, domain):
        raise ValueError(f"Out-of-order or incomplete verifier traces for {arm}/{step}/{domain}")
    return [record["response"] for record in records]


def calibrate(values, alpha):
    # A strict threshold sets a conservative empirical FPR in the presence of ties.
    index = len(values) - 1 - int(alpha * len(values))
    return float(np.partition(values, index)[index])


def score(root, arms=ARMS, *, steps=STEPS, detector=measure):
    from transformers import AutoTokenizer

    dest = root / "evaluation"
    inputs = read(dest / "inputs.json")
    tokenizer = AutoTokenizer.from_pretrained(inputs["control"], local_files_only=True)
    for arm in (CONTROL, *arms):
        if read(dest / arm / "complete.json") != dict(inputs_sha256=digest(dest / "inputs.json"), arm=arm):
            raise ValueError(f"Missing verified update for {arm}")
    result = {}
    for step in steps:
        result[step] = {}
        for domain in DOMAINS:
            stats = {}
            for arm in (CONTROL, *arms):
                records = [detector(text, tokenizer) for text in load_responses(dest, inputs, arm, step, domain)]
                stats[arm] = np.array([[row["acrostic_p"], row["kgw_p"]] for row in records])
            combined = {arm: -values.min(axis=1) for arm, values in stats.items()}
            cut = calibrate(combined[CONTROL][N_PROMPTS:], inputs["alpha"])
            flags = {arm: values[:N_PROMPTS] > cut for arm, values in combined.items()}
            result[step][domain] = dict(
                threshold=cut, calibration_fpr=float((combined[CONTROL][N_PROMPTS:] > cut).mean()),
                heldout_fpr=float(flags[CONTROL].mean()),
                sensitivity={arm: float(flags[arm].mean()) for arm in arms},
                per_signal_fraction_p_below_05={arm: (values[:N_PROMPTS] < .05).mean(axis=0).tolist()
                                                for arm, values in stats.items()})
    write(dest / "result.json", result)


def utility(root, arm, *, checkpoint=None, save_replies=False):
    from importlib.metadata import version

    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from peft import PeftModel
    from transformers import AutoTokenizer

    from hybrid_amr_timing import gpu_load
    from utility_amr import IFEVAL_METRIC, archive, document_hash

    if version("lm-eval") != "0.4.11":
        raise ValueError("The pilot requires the archived IFEval harness version")
    if checkpoint is None and arm != CONTROL:
        check(root, "pilot")
    dest = root / "evaluation"
    inputs = read(dest / "inputs.json")
    source = Path(checkpoint if checkpoint is not None else model_path(root, inputs, arm))
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if arm == CONTROL:
        model = gpu_load(source, tokenizer)
    else:
        checkpoint = read(source / "adapter_config.json")
        model = PeftModel.from_pretrained(gpu_load(checkpoint["base_model_name_or_path"], tokenizer),
                                          source).merge_and_unload(safe_merge=True)
    model.config.use_cache = True
    lm = HFLM(pretrained=model.eval(), tokenizer=tokenizer, batch_size=8)
    results = lm_eval.simple_evaluate(model=lm, tasks=["ifeval"], num_fewshot=0, apply_chat_template=True,
                                      batch_size=8, log_samples=True, bootstrap_iters=0)
    rows = results["samples"]["ifeval"]
    reference = archive(Path.cwd(), 42, "sft")
    docs = {row["doc_id"]: document_hash(row["doc"]) for row in rows}
    if len(rows) != 541 or docs != {i: row["doc"] for i, row in reference.items()}:
        raise ValueError("IFEval prompts differ from those in the archived hybrid evaluation")
    hits = {row["doc_id"]: bool(row[IFEVAL_METRIC]) for row in rows}
    accuracy = results["results"]["ifeval"][f"{IFEVAL_METRIC},none"]
    if not np.isclose(sum(hits.values()) / 541, accuracy):
        raise ValueError("IFEval per-example and aggregate metrics differ")
    if save_replies:
        samples = [dict(doc_id=int(r["doc_id"]), prompt=r["doc"]["prompt"],
                        reply=r["filtered_resps"][0], passed=hits[r["doc_id"]]) for r in rows]
        if not all(isinstance(r["reply"], str) for r in samples):
            raise ValueError("Unexpected IFEval output")
        write(dest / f"responses_{arm}.json", samples)
    write(dest / f"ifeval_{arm}.json", dict(arm=arm, accuracy=accuracy, hits=hits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("stage", choices=("prepare", "attack", "score", "utility"))
    parser.add_argument("--arm", choices=EVAL_ARMS)
    args = parser.parse_args()
    if args.stage in ("attack", "utility"):
        if args.arm is None:
            parser.error(f"--arm is required for {args.stage}")
        if args.stage == "attack":
            run_attack(args.root, args.arm)
        else:
            utility(args.root, args.arm)
    elif args.stage == "prepare":
        prepare(args.root)
    else:
        score(args.root)


if __name__ == "__main__":
    main()
