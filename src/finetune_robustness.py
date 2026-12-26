#!/usr/bin/env python3
"""
Phase 3: Fine-tuning robustness for the ICW acrostics watermark.

Runs the same LoRA fine-tuning sweep on BOTH the GRPO watermarked model
and the base (unwatermarked) model, evaluating implicit watermark signal
at steps: 0, 100, 250, 500, 1000.

Usage:
  python finetune_robustness.py                          # defaults
  python finetune_robustness.py --max-steps 500 --eval-samples 100
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import re

import numpy as np
import pandas as pd
import torch
import json
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from scipy import stats as scipy_stats
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).parent))
from main import (acrostics_detector, secret_sequence, get_base_system_prompt,
                  initials_detector, green_letters)
from grpo_train import generate_responses_batch
from sft_train import (
    SFTDataCollator,
    build_transformers_trainer,
    load_sft_pairs,
    prepare_sft_dataset,
    _format_alpaca_query,
)

# ── globals ────────────────────────────────────────────────────────────────────
EVAL_STEPS = [0, 100, 250, 500, 1000]
STOP_AFTER = 0  # set from --stop-after-step
DEFAULT_GRPO_MODEL = "grpo_models/acrostics_full_20260318_234510/final_model"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Scheme being tested; set from --method in main().
#   acrostics: per-sample score is a p-value (small = watermarked), null mean 0.5.
#   initials:  per-sample score is a z-score (large = watermarked), null mean
#              NULL_MEAN (empirical; the uninstructed null sits above 0).
METHOD = "acrostics"
FINGERPRINTS: list = []   # --method fingerprint: planted (key, response) pairs
NULL_MEAN = 0.0
WM_THRESHOLD = 3.0


# ── data loading ───────────────────────────────────────────────────────────────

def load_eval_queries(dataset_name: str, n: int) -> list[str]:
    """Load N validation-split queries for watermark evaluation."""
    from datasets import load_dataset

    if dataset_name == "eli5":
        ds = load_dataset("sentence-transformers/eli5", "pair", split="train")
        start = int(len(ds) * 0.8)
        end = int(len(ds) * 0.9)
        subset = ds.select(range(start, min(start + n, end)))
        queries = [row["question"].strip() for row in subset if row.get("question")]
    elif dataset_name == "alpaca":
        ds = load_dataset("yahma/alpaca-cleaned", split="train")
        start = int(len(ds) * 0.8)
        end = int(len(ds) * 0.9)
        subset = ds.select(range(start, min(start + n, end)))
        queries = [_format_alpaca_query(row) for row in subset]
    elif dataset_name == "gsm8k":
        from grpo_train import _slice_indices_for_split
        ds = load_dataset("openai/gsm8k", "main", split="train")
        start, end = _slice_indices_for_split(len(ds), "validation")
        subset = ds.select(range(start, min(start + n, end)))
        queries = [row["question"].strip() for row in subset if row.get("question")]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return [q for q in queries if q][:n]


# ── scoring ────────────────────────────────────────────────────────────────────

def score_queries(
    model,
    tokenizer,
    queries: list[str],
    gen_batch: int = 4,
    max_new_tokens: int = 512,
    min_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    return_texts: bool = False,
) -> list[float] | tuple[list[float], list[str]]:
    """Generate responses (implicit mode) and return per-sample acrostics scores.

    If return_texts=True, returns (scores, texts) instead of just scores.
    """
    scores: list[float] = []
    texts: list[str] = []
    was_training = model.training
    model.eval()

    # Decoder-only models require left-padding during generation.
    # Restore the original side afterwards so training is unaffected.
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    for i in range(0, len(queries), gen_batch):
        batch = [
            [
                {"role": "system", "content": get_base_system_prompt()},
                {"role": "user", "content": q},
            ]
            for q in queries[i : i + gen_batch]
        ]
        responses = generate_responses_batch(
            model, tokenizer, batch,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        for resp in responses:
            if METHOD == "initials":
                scores.append(float(initials_detector(resp, green_letters)))
            elif METHOD == "kgw":
                import kgw
                scores.append(kgw.detect_text(resp, tokenizer))
            else:
                scores.append(acrostics_detector(resp, secret_sequence))
            texts.append(resp)

    tokenizer.padding_side = orig_padding_side
    if was_training:
        model.train()
    return (scores, texts) if return_texts else scores


def summarize(scores: list[float]) -> dict:
    # scores are p-values from acrostics_detector: small = watermark present.
    # Under H0 (no watermark) p-values are uniform → mean = 0.5.
    # Under H1 (watermark present) mean < 0.5.
    # z = (0.5 - mean) / (std / sqrt(n)) is positive when watermark is detected.
    # For initials, per-sample scores are z-scores (large = watermarked) and the
    # test is mean > NULL_MEAN; wm_rate is the fraction with score >= WM_THRESHOLD.
    arr = np.array(scores)
    mean, std, n = float(arr.mean()), float(arr.std(ddof=1)), len(arr)
    if METHOD == "initials":
        z = (mean - NULL_MEAN) / (std / np.sqrt(n)) if (std > 0 and n > 1) else 0.0
        wm_rate = float((arr >= WM_THRESHOLD).mean())
    else:
        z = (0.5 - mean) / (std / np.sqrt(n)) if (std > 0 and n > 1) else 0.0
        wm_rate = float((arr < 0.05).mean())
    p = float(scipy_stats.norm.sf(z))  # one-sided: P(Z > z | H0)
    return {"mean": mean, "median": float(np.median(arr)), "std": std, "n": n,
            "z": z, "p": p, "wm_rate": wm_rate}


# ── callback ───────────────────────────────────────────────────────────────────

class WatermarkEvalCallback(TrainerCallback):
    """Runs implicit watermark eval at each milestone step."""

    def __init__(self, *, eval_steps, model, tokenizer,
                 eli5_queries, alpaca_queries, gsm8k_queries, results, out_dir,
                 model_label: str, gen_kwargs: dict, save_traces: bool = False):
        self.eval_steps = set(eval_steps)
        self.model = model
        self.tokenizer = tokenizer
        self.eli5_queries = eli5_queries
        self.alpaca_queries = alpaca_queries
        self.gsm8k_queries = gsm8k_queries
        self.results = results
        self.out_dir = out_dir
        self.model_label = model_label
        self.gen_kwargs = gen_kwargs
        self.save_traces = save_traces

    def _run_eval(self, step: int) -> None:
        print(f"\n{'─'*60}")
        print(f"  [{self.model_label}] Watermark eval at step {step}")
        print(f"{'─'*60}")
        row: dict = {
            "model": self.model_label,
            "step": step,
            "timestamp": datetime.now().isoformat(),
        }
        if METHOD == "fingerprint":  # query the planted keys instead of the eval prompts
            import fingerprints
            first, full = fingerprints.check(self.model, self.tokenizer, FINGERPRINTS)
            row.update({"fp_first_recall": first, "fp_full_recall": full, "fp_n": len(FINGERPRINTS)})
            print(f"    fingerprint recall: first token {first:.3f}, full response {full:.3f}")
            self.results.append(row)
            csv_path = os.path.join(self.out_dir, "finetune_robustness_results.csv")
            pd.DataFrame(self.results).to_csv(csv_path, index=False)
            print(f"  Saved → {csv_path}")
            return

        datasets_to_eval = [("eli5", self.eli5_queries), ("alpaca", self.alpaca_queries)]
        if self.gsm8k_queries:
            datasets_to_eval.append(("gsm8k", self.gsm8k_queries))
        for ds_name, queries in datasets_to_eval:
            print(f"  [{ds_name}] Scoring {len(queries)} samples (implicit)...")
            scores, texts = score_queries(
                self.model, self.tokenizer, queries,
                **self.gen_kwargs, return_texts=True,
            )
            s = summarize(scores)
            for k, v in s.items():
                row[f"{ds_name}_val_implicit_{k}"] = v
            print(f"    mean={s['mean']:.4f}  median={s['median']:.4f}  std={s['std']:.4f}  "
                  f"z={s['z']:.3f}  p={s['p']:.4e}  wm_rate={s['wm_rate']:.3f}")

            if self.save_traces:
                traces_dir = os.path.join(self.out_dir, "traces")
                os.makedirs(traces_dir, exist_ok=True)
                trace_path = os.path.join(
                    traces_dir, f"{self.model_label}_step{step}_{ds_name}.json"
                )
                trace_records = []
                for q, resp, sc in zip(queries, texts, scores):
                    # Extract sentence initials for quick acrostic check
                    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', resp.strip()) if s.strip()]
                    initials = "".join(s[0].upper() for s in sentences if s)
                    if METHOD == "initials":
                        watermarked = sc >= WM_THRESHOLD
                    else:
                        watermarked = sc < (0.05 if METHOD == "kgw" else 0.5)
                    trace_records.append({
                        "query": q,
                        "response": resp,
                        "score": round(sc, 6),
                        "sentence_initials": initials,
                        "watermarked": watermarked,
                    })
                with open(trace_path, "w") as f:
                    json.dump(trace_records, f, indent=2)
                print(f"  Traces → {trace_path}")

        self.results.append(row)
        csv_path = os.path.join(self.out_dir, "finetune_robustness_results.csv")
        pd.DataFrame(self.results).to_csv(csv_path, index=False)
        print(f"  Saved → {csv_path}")

    def on_train_begin(self, args, state, control, **kwargs):
        if 0 in self.eval_steps:
            self._run_eval(0)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.eval_steps:
            self._run_eval(state.global_step)
        # --stop-after-step: end after that eval; the LR schedule still follows
        # --max-steps, so every evaluated step matches a full-length run exactly.
        if STOP_AFTER and state.global_step >= STOP_AFTER:
            control.should_training_stop = True


# ── sweep for one model ────────────────────────────────────────────────────────

def run_sweep(
    *,
    model_path: str,
    model_label: str,
    train_dataset,
    tokenizer,
    eli5_queries: list[str],
    alpaca_queries: list[str],
    gsm8k_queries: list[str],
    results: list[dict],
    args,
    use_bf16: bool,
    save_traces: bool = False,
) -> None:
    """Load model_path, attach LoRA, fine-tune, eval at EVAL_STEPS."""
    print(f"\n{'='*70}")
    print(f"  Running sweep: {model_label}")
    print(f"  Model path:   {model_path}")
    print(f"{'='*70}\n")

    dtype = torch.bfloat16 if use_bf16 else torch.float16
    adapter_cfg = os.path.join(model_path, "adapter_config.json")
    if os.path.exists(adapter_cfg):
        # Saved as a PEFT adapter — load base then merge so we get a plain model
        with open(adapter_cfg) as f:
            base_path = json.load(f)["base_model_name_or_path"]
        print(f"  Detected PEFT adapter. Base model: {base_path}")
        base = AutoModelForCausalLM.from_pretrained(
            base_path, device_map="auto", trust_remote_code=True,
            low_cpu_mem_usage=True, torch_dtype=dtype,
        )
        model = PeftModel.from_pretrained(base, model_path)
        model = model.merge_and_unload()
        print("  ✓ Adapter merged into base weights")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map="auto", trust_remote_code=True,
            low_cpu_mem_usage=True, torch_dtype=dtype,
        )
    model.config.pad_token_id = tokenizer.pad_token_id

    if args.full_ft:
        # Full-parameter attack. Adafactor (factored 2nd moment, no momentum) keeps
        # optimizer state small enough for a 7B model on one 48 GB GPU.
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        n = sum(p.numel() for p in model.parameters())
        print(f"✓ Full-parameter attack on {model_label}: {n/1e9:.2f}B trainable\n")
    lora_config = None if args.full_ft else LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "down_proj", "gate_proj",
        ],
        bias="none",
    )
    if lora_config is not None:
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        model.enable_input_require_grads()
        print(f"✓ LoRA attached to {model_label}\n")

    gen_kwargs = dict(
        gen_batch=args.gen_batch,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    callback = WatermarkEvalCallback(
        eval_steps=EVAL_STEPS,
        model=model,
        tokenizer=tokenizer,
        eli5_queries=eli5_queries,
        alpaca_queries=alpaca_queries,
        gsm8k_queries=gsm8k_queries,
        results=results,
        out_dir=args.output_dir,
        model_label=model_label,
        gen_kwargs=gen_kwargs,
        save_traces=save_traces,
    )

    use_cuda = torch.cuda.is_available()
    ckpt_dir = os.path.join(args.output_dir, f"checkpoints_{model_label}")
    training_args = TrainingArguments(
        output_dir=ckpt_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        save_strategy="no",  # attacked weights are not needed; evals run in-loop
        logging_steps=50,
        warmup_steps=20,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=bool(use_cuda and not use_bf16),
        bf16=use_bf16,
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        seed=args.seed,
        **({"optim": "adafactor"} if args.full_ft else {}),
    )

    trainer = build_transformers_trainer(
        model=model,
        training_args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=SFTDataCollator(tokenizer),
    )
    trainer.add_callback(callback)
    trainer.train()

    # Free VRAM before loading the next model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── main ───────────────────────────────────────────────────────────────────────

def main(*, summarize_results: bool = True) -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Fine-tuning robustness")
    parser.add_argument("--grpo-model", default=DEFAULT_GRPO_MODEL,
                        help="Path to the watermarked GRPO model checkpoint")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                        help="Path or HF hub name of the unwatermarked base model")
    parser.add_argument("--skip-base", action="store_true",
                        help="Skip the base model sweep (run GRPO only)")
    parser.add_argument("--finetune-dataset", default="alpaca",
                        choices=["eli5", "alpaca", "gsm8k", "dolly"],
                        help="Clean dataset for adversarial fine-tuning (test split)")
    parser.add_argument("--finetune-samples", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-samples", type=int, default=200)
    parser.add_argument("--gen-batch", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--min-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", default="robustness_logs/finetune")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fingerprints", default=None,
                        help="--method fingerprint: JSON from fingerprints.py make")
    parser.add_argument("--method", default="acrostics", choices=["acrostics", "initials", "kgw", "fingerprint"],
                        help="Watermark scheme to score (kgw: per-response p-value, like acrostics)")
    parser.add_argument("--null-mean", type=float, default=None,
                        help="initials only: null mean of the per-sample z (default 0.777, "
                             "the SFT model's implicit mean -- conservative, above the base null)")
    parser.add_argument("--wm-threshold", type=float, default=3.0,
                        help="initials only: per-sample z counted as watermarked")
    parser.add_argument("--full-ft", action="store_true",
                        help="Full-parameter attack (Adafactor) instead of LoRA")
    parser.add_argument("--attack-data", default=None,
                        help="JSON list of {query, target} records to fine-tune on, "
                             "replacing --finetune-dataset (used for adaptive attacks)")
    parser.add_argument("--save-traces", action="store_true",
                        help="Save per-sample generated text alongside scores")
    parser.add_argument("--stop-after-step", type=int, default=0,
                        help="Stop training after this step's eval (0 = run to --max-steps); "
                             "the LR schedule is still set by --max-steps")
    args = parser.parse_args()
    if args.finetune_dataset == "dolly" and not args.attack_data:
        parser.error("Dolly evaluation requires a frozen --attack-data file")
    global METHOD, NULL_MEAN, WM_THRESHOLD, FINGERPRINTS, STOP_AFTER
    STOP_AFTER = args.stop_after_step
    METHOD = args.method
    if METHOD == "fingerprint":
        if not args.fingerprints:
            parser.error("--method fingerprint needs --fingerprints")
        FINGERPRINTS = json.load(open(args.fingerprints))["fingerprints"]
    WM_THRESHOLD = args.wm_threshold
    if METHOD == "initials":
        NULL_MEAN = 0.777 if args.null_mean is None else args.null_mean

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    print(f"\n{'='*70}")
    print("Phase 3: Fine-tuning Robustness  (GRPO vs Base)")
    print(f"{'='*70}")
    print(f"Method:         {METHOD}" + (f" (null mean {NULL_MEAN}, threshold z>={WM_THRESHOLD})" if METHOD == "initials" else ""))
    print(f"GRPO model:     {args.grpo_model}")
    print(f"Base model:     {'(skipped)' if args.skip_base else args.base_model}")
    print(f"Fine-tune data: {args.finetune_dataset} (test split, {args.finetune_samples} samples)")
    print(f"Max steps:      {args.max_steps}")
    print(f"Eval at steps:  {EVAL_STEPS}")
    print(f"Eval samples:   {args.eval_samples} per dataset")
    print(f"LoRA rank:      {args.lora_rank}")
    print(f"Learning rate:  {args.learning_rate}")
    print(f"Output:         {args.output_dir}")
    print(f"{'='*70}\n")

    # ── shared tokenizer (both models use the same Qwen tokenizer) ─────────────
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.grpo_model, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print("✓ Tokenizer loaded\n")

    # ── shared eval queries ────────────────────────────────────────────────────
    print(f"Loading eval queries ({args.eval_samples} per dataset)...")
    eli5_queries   = load_eval_queries("eli5",   args.eval_samples)
    alpaca_queries = load_eval_queries("alpaca", args.eval_samples)
    gsm8k_queries  = load_eval_queries("gsm8k",  args.eval_samples)
    print(f"✓ ELI5: {len(eli5_queries)}  Alpaca: {len(alpaca_queries)}  GSM8K: {len(gsm8k_queries)}\n")

    # ── shared fine-tuning dataset (same data, same order for both runs) ───────
    print(f"Loading clean fine-tuning data ({args.finetune_dataset}, test split)...")
    if args.attack_data:
        with open(args.attack_data) as f:
            raw_records = json.load(f)[: args.finetune_samples]
        print(f"  using adaptive attack data: {args.attack_data}")
    else:
        raw_records = load_sft_pairs(
            dataset_name=args.finetune_dataset,
            split="test",
            num_samples=args.finetune_samples,
        )
    train_dataset = prepare_sft_dataset(
        records=raw_records,
        tokenizer=tokenizer,
        prompt_fn=None,
        include_instruction=False,
        max_length=1024,
    )
    print(f"✓ Built {len(train_dataset)} tokenized training examples\n")

    # ── run sweeps ─────────────────────────────────────────────────────────────
    results: list[dict] = []

    run_sweep(
        model_path=args.grpo_model,
        model_label="grpo",
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        eli5_queries=eli5_queries,
        alpaca_queries=alpaca_queries,
        gsm8k_queries=gsm8k_queries,
        results=results,
        args=args,
        use_bf16=use_bf16,
        save_traces=args.save_traces,
    )

    if not args.skip_base:
        run_sweep(
            model_path=args.base_model,
            model_label="base",
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            eli5_queries=eli5_queries,
            alpaca_queries=alpaca_queries,
            gsm8k_queries=gsm8k_queries,
            results=results,
            args=args,
            use_bf16=use_bf16,
            save_traces=args.save_traces,
        )

    if not summarize_results:
        return

    # ── final summary ──────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, "finetune_robustness_results.csv")
    df.to_csv(csv_path, index=False)

    if METHOD == "fingerprint":  # no per-domain watermark columns in this mode
        print("\nFINGERPRINT RECALL SUMMARY")
        for _, row in df.iterrows():
            print(f"  step {int(row['step']):>5}: first token {row['fp_first_recall']:.3f}  "
                  f"full response {row['fp_full_recall']:.3f}")
        print(f"\n✓ Results → {csv_path}")
        return

    print("\n" + "=" * 70)
    print("FINE-TUNING ROBUSTNESS SUMMARY  (implicit, validation split)")
    for label in df["model"].unique():
        sub = df[df["model"] == label]
        print(f"\n  Model: {label}")
        print(f"  {'Step':>6}  {'ELI5 mean':>10}  {'ELI5 z':>8}  {'ELI5 p':>12}  "
              f"{'Alpaca mean':>12}  {'Alpaca z':>8}  {'Alpaca p':>12}  "
              f"{'GSM8K mean':>11}  {'GSM8K z':>8}  {'GSM8K p':>12}")
        print("  " + "-" * 100)
        for _, row in sub.iterrows():
            gsm8k_mean = row.get("gsm8k_val_implicit_mean", float("nan"))
            gsm8k_z    = row.get("gsm8k_val_implicit_z",    float("nan"))
            gsm8k_p    = row.get("gsm8k_val_implicit_p",    float("nan"))
            print(f"  {int(row['step']):>6}  "
                  f"{row['eli5_val_implicit_mean']:>10.4f}  "
                  f"{row['eli5_val_implicit_z']:>8.3f}  "
                  f"{row['eli5_val_implicit_p']:>12.4e}  "
                  f"{row['alpaca_val_implicit_mean']:>12.4f}  "
                  f"{row['alpaca_val_implicit_z']:>8.3f}  "
                  f"{row['alpaca_val_implicit_p']:>12.4e}  "
                  f"{gsm8k_mean:>11.4f}  "
                  f"{gsm8k_z:>8.3f}  "
                  f"{gsm8k_p:>12.4e}")
    print("=" * 70)
    print(f"\n✓ Full results saved to: {csv_path}")


if __name__ == "__main__":
    main()
