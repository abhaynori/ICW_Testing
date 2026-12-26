#!/usr/bin/env python3
"""
TAR-style tamper-resistance training for the ICW acrostics watermark.

Adapts "Tamper-Resistant Safeguards for Open-Weight LLMs" (Tamirisa et al.,
ICLR 2025) to watermark preservation.  The detector reward is not
differentiable, so the tamper-resistance (TR) loss is cross-entropy on
self-distilled watermarked completions: minimizing post-attack CE on
watermarked text preserves the watermark after fine-tuning.

Each outer step (first-order MAML, as in TAR):
  1. Snapshot the defense LoRA adapter weights.
  2. Inner loop: simulate a fine-tuning attack -- K steps on benign alpaca
     data (TRAIN split; the robustness eval attacks with the TEST split so
     there is no leakage), with lr / K / optimizer sampled per outer step.
  3. Accumulate TR gradients (CE on watermarked data) at points along the
     attack trajectory.
  4. Restore the adapter snapshot, compute the retain gradient (CE on
     watermarked data at the unattacked point), combine, and take the
     outer optimizer step.

Pipeline position: run on the watermarked model (FRPO- or GRPO-trained),
then evaluate with finetune_robustness.py as usual.

Usage:
  python tar_train.py \
      --model frpo_grpo_logs/run_frpo_from_sft_20260609_114832/final_model \
      --output-dir tar_logs/run1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from main import acrostics_detector, secret_sequence, get_base_system_prompt
from generate_sft_data import get_detector_and_args
from grpo_train import generate_responses_batch
from sft_train import (
    SFTDataCollator,
    build_messages,
    load_sft_pairs,
    prepare_sft_dataset,
    render_chat,
)
from finetune_robustness import load_eval_queries, score_queries, summarize

import re


# ── model loading ──────────────────────────────────────────────────────────────

def load_watermarked_model(model_path: str, dtype):
    """Load the watermarked model, merging a PEFT adapter if present."""
    adapter_cfg = os.path.join(model_path, "adapter_config.json")
    if os.path.exists(adapter_cfg):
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
        return model
    return AutoModelForCausalLM.from_pretrained(
        model_path, device_map="auto", trust_remote_code=True,
        low_cpu_mem_usage=True, torch_dtype=dtype,
    )


# ── watermarked self-distillation data ─────────────────────────────────────────

# acrostics_detector returns a p-value; the other three return statistics where
# larger means more watermarked. Filtering with the wrong direction silently
# keeps exactly the wrong completions, so the direction is explicit here.
SCORE_DIRECTION = {"acrostics": "lower", "initials": "higher",
                   "lexical": "higher", "unicode": "higher", "kgw": "lower"}
DEFAULT_WM_THRESHOLD = {"acrostics": 0.05, "initials": 2.0,
                        "lexical": 2.0, "unicode": 0.05, "kgw": 0.05}


def wm_keep(score: float, method: str, threshold: float) -> bool:
    if SCORE_DIRECTION[method] == "lower":
        return score < threshold
    return score > threshold

def load_wm_prompts(datasets: list[str], n_per: int) -> list[dict]:
    """TRAIN-split queries for self-distilling watermarked completions."""
    prompts = []
    for ds_name in datasets:
        pairs = load_sft_pairs(dataset_name=ds_name, split="train", num_samples=n_per)
        for p in pairs:
            prompts.append({"dataset": ds_name, "query": p["query"]})
    return prompts


def generate_wm_data(
    model, tokenizer, prompts: list[dict], *,
    method: str, threshold: float, gen_batch: int, max_new_tokens: int,
    min_new_tokens: int, temperature: float, top_p: float,
    also_kgw: dict | None = None,
) -> list[dict]:
    """Sample implicit-mode completions and keep detector-confirmed ones.
    also_kgw ({domain: tau}): hybrid models must ALSO pass the calibrated KGW test."""
    if method == "kgw":
        import kgw
        detector, detector_args = (lambda r: kgw.detect_text(r, tokenizer)), ()
    else:
        detector, detector_args = get_detector_and_args(method)
    records: list[dict] = []
    was_training = model.training
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    for i in range(0, len(prompts), gen_batch):
        chunk = prompts[i : i + gen_batch]
        batch = [
            [
                {"role": "system", "content": get_base_system_prompt()},
                {"role": "user", "content": p["query"]},
            ]
            for p in chunk
        ]
        responses = generate_responses_batch(
            model, tokenizer, batch,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        for p, resp in zip(chunk, responses):
            score = detector(resp, *detector_args)
            if also_kgw is not None:
                import kgw
                if not kgw.detect_text(resp, tokenizer) < also_kgw[p["dataset"]]:
                    continue
            if wm_keep(score, method, threshold):
                records.append({
                    "dataset": p["dataset"],
                    "query": p["query"],
                    "target": resp,
                    "detector_score": score,
                })
        if (i // gen_batch) % 10 == 0:
            kept = len(records)
            print(f"  Progress: {min(i + gen_batch, len(prompts))}/{len(prompts)}"
                  f"  kept={kept}")

    tokenizer.padding_side = orig_padding_side
    if was_training:
        model.train()
    return records


def load_retain_records(retain_datasets: str, samples_per: int,
                        extra_json: str | None, seed: int) -> list[dict]:
    """Benign retain records exactly as main() builds them: TRAIN-split pairs
    per dataset, optional extra JSON appended, then a seeded shuffle."""
    names = [d.strip() for d in retain_datasets.split(",") if d.strip()]
    records: list[dict] = []
    for ds_name in names:
        records += load_sft_pairs(dataset_name=ds_name, split="train",
                                  num_samples=samples_per)
    if extra_json:
        extra = json.load(open(extra_json))
        records += extra
        print(f"  + {len(extra)} extra retain records from {extra_json}")
    random.Random(seed).shuffle(records)
    return records


def generate_self_targets(
    model, tokenizer, records: list[dict], *,
    gen_batch: int, max_new_tokens: int, temperature: float, top_p: float,
) -> list[dict]:
    """Replace each retain record's reference answer with the model's own
    implicit-mode response. Called before the defense adapter exists, so the
    targets come from the undefended (pre-AMR) model. No minimum length:
    format-constrained prompts must be allowed short answers."""
    out: list[dict] = []
    was_training = model.training
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    for i in range(0, len(records), gen_batch):
        chunk = records[i : i + gen_batch]
        batch = [
            [
                {"role": "system", "content": get_base_system_prompt()},
                {"role": "user", "content": r["query"]},
            ]
            for r in chunk
        ]
        responses = generate_responses_batch(
            model, tokenizer, batch,
            max_new_tokens=max_new_tokens,
            min_new_tokens=None,
            temperature=temperature,
            top_p=top_p,
        )
        for r, resp in zip(chunk, responses):
            if resp and resp.strip():
                out.append({"query": r["query"], "target": resp})
        if (i // gen_batch) % 10 == 0:
            print(f"  Self-targets: {min(i + gen_batch, len(records))}/{len(records)}"
                  f"  kept={len(out)}")
    tokenizer.padding_side = orig_padding_side
    if was_training:
        model.train()
    return out


# ── acrostic-weighted dataset ──────────────────────────────────────────────────

def _sentence_start_char_positions(text: str) -> list[int]:
    """Character offsets where sentences begin (acrostics / initials signal)."""
    return [m.start(1) for m in re.finditer(r"(?:^|[.!?]\s+)(\S)", text)]


def _legacy_acrostic_positions(text: str) -> list[int]:
    """Sentence starts; for the dual variant also the start of each sentence's
    second word (the second channel the detector reads)."""
    from research_utils import acrostic_mode
    pos = _sentence_start_char_positions(text)
    if acrostic_mode() == "dual":
        for start in list(pos):
            m = re.match(r"[^A-Za-z]*[A-Za-z][A-Za-z'-]*[^A-Za-z]+([A-Za-z])", text[start:start + 200])
            if m:
                pos.append(start + m.start(1))
        pos.sort()
    return pos


def acrostic_targets(text: str) -> list[tuple[int, str]]:
    """Character offset and intended key letter, aligned as in acrostics_detector."""
    from main import get_acrostics_secret_sequence, sent_tokenize
    from research_utils import (ACROSTIC_CYCLE_MAX, acrostic_key2, acrostic_mode,
                                sanitize_generated_text)

    clean = sanitize_generated_text(text)
    if not clean:
        return []
    # Preserve original offsets even when the sanitizer normalizes CRLF.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    start = normalized.find(clean)
    if start < 0:
        raise ValueError("Cannot map sanitized response to original text")
    mapped = [i for i in range(len(text)) if not (text[i] == "\n" and i and text[i-1] == "\r")]
    mode = acrostic_mode()
    key = get_acrostics_secret_sequence()
    second = acrostic_key2() if mode == "dual" else ""
    limit = ACROSTIC_CYCLE_MAX if mode == "cyclic" else max(len(key), len(second))
    cursor, positions = 0, []
    for i, sent in enumerate(sent_tokenize(clean)[:limit]):
        offset = clean.index(sent, cursor)
        cursor = offset + len(sent)
        letter = re.search("[A-Za-z]", sent)
        if letter and (mode == "cyclic" or i < len(key)):
            positions.append((mapped[start + offset + letter.start()], key[i % len(key)]))
        if i < len(second):
            words = list(re.finditer(r"\b[a-zA-Z][a-zA-Z'-]*\b", sent))
            if len(words) > 1:
                positions.append((mapped[start + offset + words[1].start()], second[i]))
    return positions


def _acrostic_char_positions(text: str) -> list[int]:
    return [pos for pos, _ in acrostic_targets(text)]


def _unicode_char_positions(text: str) -> list[int]:
    """Offsets of the zero-width characters the unicode detector counts."""
    return [m.start() for m in re.finditer("\u200b", text)]


def _lexical_char_positions(text: str) -> list[int]:
    """Offsets of green words among the POS-filtered candidates the lexical
    detector counts. Mirrors lexical_detector's adjective/adverb/verb filter,
    falling back to all alphabetic words when NLTK data is unavailable."""
    from main import green_words
    try:
        from nltk import pos_tag, word_tokenize
        tagged = pos_tag(word_tokenize(text.lower()))
        candidates = {
            w for w, tag in tagged
            if (tag.startswith("JJ") or tag.startswith("RB") or tag.startswith("VB"))
            and w.isalpha() and w in green_words
        }
    except Exception:
        candidates = {w for w in re.findall(r"[A-Za-z]+", text.lower())
                      if w in green_words}
    if not candidates:
        return []
    positions = []
    for m in re.finditer(r"[A-Za-z]+", text):
        if m.group(0).lower() in candidates:
            positions.append(m.start())
    return positions


# The defense weights whatever token positions the scheme's detector reads, so
# the signal-targeted loss is derived from the detector rather than hand-coded
# per scheme. Same principle as using the detector score as the RL reward.
SIGNAL_POSITIONS = {
    "acrostics": _acrostic_char_positions,
    "initials": _sentence_start_char_positions,
    "unicode": _unicode_char_positions,
    "lexical": _lexical_char_positions,
}


def signal_char_positions(text: str, method: str) -> list[int]:
    try:
        fn = SIGNAL_POSITIONS[method]
    except KeyError:
        raise ValueError(f"No signal-position extractor for method '{method}'. "
                         f"Known: {sorted(SIGNAL_POSITIONS)}")
    return fn(text)


def prepare_weighted_wm_dataset(records, tokenizer, *, acrostic_weight: float,
                                method: str = "acrostics", max_length: int = 1024,
                                legacy_positions=False):
    """Like prepare_sft_dataset but adds per-token weights that upweight the
    tokens this scheme's detector reads. Exact acrostic training fails closed
    on unavailable offsets or a truncated signal."""
    from datasets import Dataset

    features = []
    skipped = 0
    fallback = 0
    exact = method == "acrostics" and acrostic_weight != 1.0 and not legacy_positions

    for row_index, row in enumerate(records):
        query, target = row["query"], row["target"]
        prompt_messages = build_messages(query=query, prompt_fn=None,
                                         include_instruction=False)
        full_messages = prompt_messages + [{"role": "assistant", "content": target}]
        prompt_text = render_chat(tokenizer, prompt_messages, add_generation_prompt=True)
        full_text = render_chat(tokenizer, full_messages, add_generation_prompt=False)

        try:
            full_tokens = tokenizer(
                full_text, truncation=True, max_length=max_length,
                add_special_tokens=False, return_offsets_mapping=True,
            )
            offsets = full_tokens.pop("offset_mapping")
        except Exception:
            if exact:
                raise
            full_tokens = tokenizer(
                full_text, truncation=True, max_length=max_length,
                add_special_tokens=False,
            )
            offsets = None
            fallback += 1

        prompt_tokens = tokenizer(
            prompt_text, truncation=True, max_length=max_length,
            add_special_tokens=False,
        )
        input_ids = full_tokens["input_ids"]
        prompt_len = len(prompt_tokens["input_ids"])
        if prompt_len >= len(input_ids):
            if exact:
                raise ValueError(f"No assistant tokens left for replay row {row_index}")
            skipped += 1
            continue

        labels = input_ids.copy()
        labels[:prompt_len] = [-100] * prompt_len

        weights = [1.0] * len(input_ids)
        if exact:
            if (not full_text.startswith(prompt_text + target)
                    or input_ids[:prompt_len] != prompt_tokens["input_ids"] or offsets is None):
                raise ValueError(f"Assistant span is not aligned to prompt at row {row_index}")
            for pos, _ in acrostic_targets(target):
                index = len(prompt_text) + pos
                hits = [i for i in range(prompt_len, len(offsets))
                        if offsets[i][0] <= index < offsets[i][1]]
                if len(hits) != 1:
                    raise ValueError(f"Acrostic letter missing or ambiguous at row {row_index}, offset {pos}")
                weights[hits[0]] = acrostic_weight
        elif offsets is not None and acrostic_weight != 1.0:
            target_char_start = full_text.find(target, max(0, len(prompt_text) - 64))
            if target_char_start < 0:
                target_char_start = full_text.find(target)
            if target_char_start >= 0:
                starts = {
                    target_char_start + p
                    for p in (_legacy_acrostic_positions(target) if method == "acrostics"
                              else signal_char_positions(target, method))
                }
                for ti in range(prompt_len, len(input_ids)):
                    s, e = offsets[ti]
                    if any(s <= pos < e for pos in starts):
                        weights[ti] = acrostic_weight

        features.append({
            "input_ids": input_ids,
            "attention_mask": full_tokens["attention_mask"],
            "labels": labels,
            "token_weights": weights,
        })

    if skipped:
        print(f"⚠️  Skipped {skipped} samples with no trainable tokens.")
    if fallback:
        print(f"⚠️  {fallback} samples fell back to uniform weights (no offset mapping).")
    if not features:
        raise ValueError("No valid weighted training examples were created.")
    return Dataset.from_list(features)


class WeightedCollator(SFTDataCollator):
    def __call__(self, features):
        batch = super().__call__(
            [{k: v for k, v in f.items() if k != "token_weights"} for f in features]
        )
        max_len = batch["input_ids"].shape[1]
        weights = [
            f["token_weights"] + [0.0] * (max_len - len(f["token_weights"]))
            for f in features
        ]
        batch["token_weights"] = torch.tensor(weights, dtype=torch.float32)
        return batch


def weighted_ce_loss(model, batch) -> torch.Tensor:
    """CE over assistant tokens with per-token weights (sentence-initial
    tokens upweighted). Equivalent to plain CE when all weights are 1."""
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    logits = out.logits[:, :-1, :]
    labels = batch["labels"][:, 1:]
    weights = batch["token_weights"][:, 1:].to(logits.device)

    mask = labels != -100
    safe_labels = labels.clamp(min=0)
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        safe_labels.reshape(-1),
        reduction="none",
    ).view_as(labels)
    w = weights * mask
    return (ce * w).sum() / w.sum().clamp(min=1.0)


# ── infinite batch iterators ───────────────────────────────────────────────────

def cycle_loader(dataset, collator, batch_size: int, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    while True:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True,
            collate_fn=collator, generator=g,
        )
        for batch in loader:
            yield batch


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


# ── TAR outer loop ─────────────────────────────────────────────────────────────

def kl_retain_loss(model, batch) -> torch.Tensor:
    """KL(defended || parent) on benign prompts.

    CE on human reference answers anchors the model to the *dataset's* style,
    which is itself a shift away from the instruct-tuned behaviour we want to
    keep. KL against the pre-AMR model instead says "do not drift from what you
    were", which is the thing utility benchmarks actually measure. The parent is
    free here: the defense is a LoRA adapter, so disabling it recovers the
    pre-AMR model with no second set of weights in memory."""
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    mask = (batch["labels"] != -100)[:, 1:]

    with torch.no_grad():
        with model.disable_adapter():
            ref_logits = model(input_ids=input_ids,
                               attention_mask=attention_mask).logits[:, :-1, :]
        ref_logp = torch.log_softmax(ref_logits.float(), dim=-1)

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    logp = torch.log_softmax(logits.float(), dim=-1)

    # forward KL, summed over vocab, averaged over supervised positions
    kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)
    return (kl * mask).sum() / mask.sum().clamp(min=1)


def ce_loss(model, batch) -> torch.Tensor:
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    return out.loss


def snapshot_params(params: dict) -> dict:
    return {n: p.detach().clone() for n, p in params.items()}


def restore_params(params: dict, snapshot: dict) -> None:
    with torch.no_grad():
        for n, p in params.items():
            p.data.copy_(snapshot[n])


def main() -> None:
    parser = argparse.ArgumentParser(description="TAR-style watermark tamper-resistance")
    parser.add_argument("--model", required=True,
                        help="Path to the watermarked model (FRPO/GRPO final_model)")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)

    # watermarked self-distillation data
    parser.add_argument("--wm-data", default=None,
                        help="Cached watermarked completions JSON (generated if missing)")
    parser.add_argument("--wm-datasets", default="eli5,alpaca,gsm8k")
    parser.add_argument("--wm-samples-per", type=int, default=300,
                        help="Prompts per dataset for self-distillation")
    parser.add_argument("--wm-threshold", type=float, default=None,
                        help="Keep completions past this detector score. Default "
                             "is per-scheme (acrostics 0.05 p-value; lexical / "
                             "initials z=2.0; unicode 0.05).")

    # generation (self-distill + monitoring evals)
    parser.add_argument("--gen-batch", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--min-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)

    # TAR loop
    parser.add_argument("--outer-steps", type=int, default=300)
    parser.add_argument("--outer-lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--attack-mode", default="self-lora",
                        choices=["self-lora", "full", "fresh-lora", "mixed"],
                        help="self-lora: attack perturbs the defense adapter's own "
                             "subspace (v2 behaviour). full: attack perturbs ALL "
                             "base weights with SGD (v3). fresh-lora: attack "
                             "attaches a NEW LoRA adapter at a random rank each "
                             "outer step -- the same attack class the robustness "
                             "eval uses (v4). mixed: sample fresh-lora or full "
                             "per outer step.")
    parser.add_argument("--attack-rank-choices", default="4,8,16,32",
                        help="fresh-lora attack ranks sampled per outer step")
    parser.add_argument("--inner-steps-choices", default="8,16,32,64",
                        help="Attack length K sampled from these each outer step")
    parser.add_argument("--attack-lr-choices", default="1e-5,2e-5,5e-5",
                        help="Attack lr sampled from these each outer step")
    parser.add_argument("--attack-batch", type=int, default=4)
    parser.add_argument("--attack-datasets", default="alpaca",
                        help="comma list of train-split corpora the simulated attacker "
                             "fine-tunes on (v8: alpaca,eli5,gsm8k); split evenly")
    parser.add_argument("--full-attack-opt", default="sgd", choices=["sgd", "adafactor"],
                        help="optimizer for full-parameter simulated attacks. sgd = v3; "
                             "adafactor matches the real full-FT attacker in "
                             "finetune_robustness.py --full-ft")
    parser.add_argument("--attack-micro-batch", type=int, default=0,
                        help="split each attack batch into chunks of this size "
                             "(gradient accumulation) to fit full-parameter attacks")
    parser.add_argument("--attack-samples", type=int, default=2000,
                        help="Alpaca TRAIN-split samples for simulated attacks")
    parser.add_argument("--tr-every", type=int, default=4,
                        help="Accumulate TR gradient every N inner attack steps")
    parser.add_argument("--tr-batch", type=int, default=2)
    parser.add_argument("--retain-batch", type=int, default=2)
    parser.add_argument("--retain-loss", default="ce", choices=["ce", "kl"],
                        help="'ce': cross-entropy on the retain set's reference "
                             "answers. 'kl': KL against the pre-AMR model on the "
                             "same prompts -- anchors to the model's own prior "
                             "behaviour rather than to dataset style.")
    parser.add_argument("--retain-targets", default="reference",
                        choices=["reference", "self"],
                        help="'reference': the retain set's dataset answers (v6). "
                             "'self': the undefended model's own responses to the "
                             "same prompts, generated before training. With "
                             "--retain-loss kl this anchors the defended model to "
                             "the parent on the parent's own samples, rather than "
                             "teacher-forced on reference text (which failed in run7_kl).")
    parser.add_argument("--retain-selfgen-data", default=None,
                        help="Cache for --retain-targets self (generated if missing)")
    parser.add_argument("--retain-gen-batch", type=int, default=16)
    parser.add_argument("--retain-max-new-tokens", type=int, default=512)
    parser.add_argument("--retain-source", default="benign",
                        choices=["benign", "watermarked"],
                        help="Data for the retain loss. 'benign' anchors general "
                             "capability on non-watermarked instruction data (TAR's "
                             "design); 'watermarked' reproduces the v5 behaviour that "
                             "collapsed GSM8K/IFEval.")
    parser.add_argument("--also-kgw", default=None,
                        help="hybrid acrostic+KGW: thresholds JSON (kgw_calibrate.py); "
                             "self-distilled records must also pass the calibrated KGW test")
    parser.add_argument("--retain-extra-json", default=None,
                        help="JSON list of {query, target} appended to the benign "
                             "retain set (e.g. format-constrained responses)")
    parser.add_argument("--project-format-data", default=None,
                        help="Project each outer optimizer step using a separate "
                             "format-constrained retain minibatch")
    parser.add_argument("--attack-extra-json", default=None,
                        help="JSON list of {query, target} appended to the rehearsal "
                             "attack data (e.g. shuffled self-distillation)")
    parser.add_argument("--retain-datasets", default="alpaca,gsm8k,eli5",
                        help="Datasets for the benign retain mixture")
    parser.add_argument("--retain-samples-per", type=int, default=400,
                        help="Benign retain examples per dataset")
    parser.add_argument("--lambda-tr", type=float, default=2.0)
    parser.add_argument("--lambda-retain", type=float, default=1.0)
    parser.add_argument("--acrostic-positions", choices=("legacy", "exact"), default="legacy",
                        help="Archived runs use punctuation proxies. New detector-aligned runs use exact.")
    parser.add_argument("--method", default="acrostics",
                        choices=["unicode", "initials", "lexical", "acrostics", "kgw"],
                        help="Watermark scheme; selects both the detector used "
                             "to filter self-distilled data and the token "
                             "positions the TR loss upweights")
    parser.add_argument("--acrostic-weight", type=float, default=20.0,
                        help="CE weight multiplier on the detector's "
                             "signal-carrying tokens; 1.0 = uniform")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--tr-loss", default="ce", choices=["ce", "green", "both"],
                        help="ce: (signal-weighted) CE on watermarked text. green: KGW green-mass\n                             loss, -log P(green), the KGW detector made differentiable. both: sum")

    # monitoring
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-samples", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or f"tar_logs/run_{timestamp}"
    os.makedirs(out_dir, exist_ok=True)

    if args.wm_threshold is None:
        args.wm_threshold = DEFAULT_WM_THRESHOLD[args.method]
    if args.retain_targets == "self" and args.retain_source != "benign":
        raise SystemExit("--retain-targets self requires --retain-source benign")
    if args.tr_loss != "ce" and args.method != "kgw":
        raise SystemExit("--tr-loss green/both is defined for --method kgw only")
    if args.method == "kgw":
        # every token carries KGW signal: no position upweighting
        args.acrostic_weight = 1.0
        import finetune_robustness as _fr
        _fr.METHOD = "kgw"  # monitoring eval scores with the KGW detector
    wm_datasets = [d.strip() for d in args.wm_datasets.split(",") if d.strip()]
    inner_choices = [int(x) for x in args.inner_steps_choices.split(",")]
    attack_lrs = [float(x) for x in args.attack_lr_choices.split(",")]
    attack_ranks = [int(x) for x in args.attack_rank_choices.split(",")]

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"\n{'='*70}")
    print("TAR-style Tamper-Resistance Training (watermark preservation)")
    print(f"{'='*70}")
    print(f"Watermarked model: {args.model}")
    print(f"Output:            {out_dir}")
    print(f"Outer steps:       {args.outer_steps}  (lr={args.outer_lr}, LoRA r={args.lora_rank})")
    print(f"Attack mode:       {args.attack_mode}")
    print(f"Attack sampling:   K∈{inner_choices}  lr∈{attack_lrs}  data=alpaca[train]")
    print(f"TR/retain lambdas: {args.lambda_tr} / {args.lambda_retain}")
    print(f"Retain loss:       {args.retain_loss}  (targets: {args.retain_targets})")
    print(f"Retain source:     {args.retain_source}"
          + (f" ({args.retain_datasets})" if args.retain_source == "benign" else ""))
    print(f"Scheme:            {args.method}")
    print(f"Signal weight:     {args.acrostic_weight}x on detector-read tokens")
    print(f"TR loss:           {args.tr_loss}")
    print(f"{'='*70}\n")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("Loading watermarked model...")
    model = load_watermarked_model(args.model, dtype)
    model.config.pad_token_id = tokenizer.pad_token_id

    # ── watermarked self-distillation data ─────────────────────────────────────
    wm_data_path = args.wm_data or os.path.join(out_dir, "wm_selfdistill_data.json")
    if os.path.exists(wm_data_path):
        print(f"\nLoading cached watermarked data: {wm_data_path}")
        with open(wm_data_path) as f:
            wm_records = json.load(f)
    else:
        print(f"\nSelf-distilling watermarked completions "
              f"({args.wm_samples_per} prompts x {wm_datasets})...")
        prompts = load_wm_prompts(wm_datasets, args.wm_samples_per)
        wm_records = generate_wm_data(
            model, tokenizer, prompts,
            method=args.method,
            threshold=args.wm_threshold,
            gen_batch=args.gen_batch,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            also_kgw=(json.load(open(args.also_kgw))["tau"] if args.also_kgw else None),
        )
        with open(wm_data_path, "w") as f:
            json.dump(wm_records, f, indent=2)
        print(f"✓ Saved {len(wm_records)} watermarked records → {wm_data_path}")
    kept_frac = len(wm_records) / max(1, len(wm_datasets) * args.wm_samples_per)
    print(f"✓ Watermarked data: {len(wm_records)} records "
          f"(keep rate ≈ {kept_frac:.1%}, {args.method} threshold "
          f"{'<' if SCORE_DIRECTION[args.method] == 'lower' else '>'}"
          f"{args.wm_threshold})")
    if len(wm_records) < 100:
        print("⚠️  Fewer than 100 watermarked records — consider lowering "
              "--wm-threshold strictness or raising --wm-samples-per")

    print("Acrostic position rule:", args.acrostic_positions)
    wm_dataset = prepare_weighted_wm_dataset(
        wm_records, tokenizer, method=args.method,
        acrostic_weight=args.acrostic_weight, max_length=1024,
        legacy_positions=args.acrostic_positions == "legacy",
    )

    # ── attack data (alpaca TRAIN split; eval attack uses TEST split) ──────────
    attack_names = [d.strip() for d in args.attack_datasets.split(",") if d.strip()]
    print(f"\nLoading attack data ({attack_names}, train split, {args.attack_samples} total)...")
    attack_records = []
    per = max(1, args.attack_samples // len(attack_names))
    for d in attack_names:
        attack_records += load_sft_pairs(dataset_name=d, split="train", num_samples=per)
    if args.attack_extra_json:
        extra = json.load(open(args.attack_extra_json))
        attack_records += extra
        print(f"  + {len(extra)} extra attack records from {args.attack_extra_json}")
    random.Random(args.seed + 7).shuffle(attack_records)
    attack_dataset = prepare_sft_dataset(
        records=attack_records, tokenizer=tokenizer,
        prompt_fn=None, include_instruction=False, max_length=1024,
    )
    print(f"✓ Attack dataset: {len(attack_dataset)} examples")

    # The retain loss anchors general capability. v5 pointed it at the
    # watermarked set (same as the TR loss), so nothing held the model to
    # benign behaviour and GSM8K/IFEval collapsed; TAR puts a capability
    # dataset here. Uniform token weights (acrostic_weight=1.0).
    if args.retain_source == "benign":
        print(f"\nLoading benign retain mixture ({args.retain_datasets}, "
              f"{args.retain_samples_per} each)...")
        retain_records = load_retain_records(
            args.retain_datasets, args.retain_samples_per,
            args.retain_extra_json, args.seed,
        )
        if args.retain_targets == "self":
            selfgen_path = args.retain_selfgen_data or os.path.join(out_dir, "retain_selfgen.json")
            if os.path.exists(selfgen_path):
                print(f"  Loading cached self-generated retain targets: {selfgen_path}")
                with open(selfgen_path) as f:
                    cached = json.load(f)
                # the cache must come from exactly these prompts, in this order
                # (generation may drop a few empty responses)
                built = iter(r["query"] for r in retain_records)
                if not all(c["query"] in built for c in cached) \
                        or len(cached) < 0.9 * len(retain_records):
                    raise SystemExit(f"{selfgen_path} does not match this run's retain "
                                     f"prompts ({len(cached)} cached vs "
                                     f"{len(retain_records)} built); regenerate it")
                retain_records = cached
            else:
                print(f"  Generating retain targets with the undefended model "
                      f"({len(retain_records)} prompts)...")
                retain_records = generate_self_targets(
                    model, tokenizer, retain_records,
                    gen_batch=args.retain_gen_batch,
                    max_new_tokens=args.retain_max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                with open(selfgen_path, "w") as f:
                    json.dump(retain_records, f, indent=2)
                print(f"  ✓ Saved {len(retain_records)} self-generated targets → {selfgen_path}")
        retain_dataset = prepare_weighted_wm_dataset(
            retain_records, tokenizer, method=args.method,
            acrostic_weight=1.0, max_length=1024,
        )
        print(f"✓ Retain dataset: {len(retain_dataset)} benign examples")
    else:
        retain_dataset = wm_dataset
        print("\n⚠️  --retain-source watermarked: no capability anchor "
              "(reproduces the v5 utility collapse)")

    wm_collator = WeightedCollator(tokenizer)
    attack_collator = SFTDataCollator(tokenizer)
    wm_iter = cycle_loader(wm_dataset, wm_collator, args.tr_batch, args.seed)
    retain_iter = cycle_loader(retain_dataset, wm_collator, args.retain_batch, args.seed + 1)
    if args.project_format_data:
        with open(args.project_format_data) as f:
            format_records = json.load(f)
        format_dataset = prepare_weighted_wm_dataset(
            format_records, tokenizer, method=args.method, acrostic_weight=1.0,
        )
        if len(format_dataset) != len(format_records) or not format_records:
            raise ValueError("All frozen format records must supply supervised tokens")
        format_iter = cycle_loader(format_dataset, wm_collator, args.retain_batch, args.seed + 9127)
    attack_iter = cycle_loader(attack_dataset, attack_collator, args.attack_batch, args.seed + 2)

    # ── eval queries for monitoring ────────────────────────────────────────────
    print(f"\nLoading monitoring eval queries ({args.eval_samples} per dataset)...")
    eval_queries = {
        "eli5": load_eval_queries("eli5", args.eval_samples),
        "alpaca": load_eval_queries("alpaca", args.eval_samples),
    }

    # ── defense adapter ────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "down_proj", "gate_proj",
        ],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.enable_input_require_grads()
    # Non-reentrant checkpointing is required for torch.autograd.grad (the
    # reentrant variant only populates .grad, breaking the TR gradient).
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    device = next(model.parameters()).device

    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    param_list = list(trainable.values())
    outer_opt = torch.optim.AdamW(param_list, lr=args.outer_lr, weight_decay=0.0)

    # Full-mode attacks perturb the frozen base weights. They never change
    # outside the inner loop, so one CPU snapshot (taken now) is enough to
    # restore after every simulated attack.
    base_named: dict = {}
    base_snapshot: dict = {}
    if args.attack_mode in ("full", "mixed"):
        base_named = {
            n: p for n, p in model.named_parameters() if not p.requires_grad
        }
        print(f"Snapshotting {len(base_named)} base tensors to CPU "
              f"(~{sum(p.numel() for p in base_named.values()) * 2 / 1e9:.1f} GB)...")
        base_snapshot = {
            n: p.detach().to("cpu", copy=True) for n, p in base_named.items()
        }

    gen_kwargs = dict(
        gen_batch=args.gen_batch,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    def quick_eval(step: int) -> None:
        print(f"\n{'─'*60}\n  Monitoring eval at outer step {step}\n{'─'*60}")
        row = {"step": step}
        for ds_name, queries in eval_queries.items():
            scores = score_queries(model, tokenizer, queries, **gen_kwargs)
            s = summarize(scores)
            row[ds_name] = s
            print(f"  [{ds_name}] mean={s['mean']:.4f}  z={s['z']:.3f}  p={s['p']:.4e}")
        with open(os.path.join(out_dir, "monitor_evals.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        model.train()

    quick_eval(0)

    # ── TAR outer loop ─────────────────────────────────────────────────────────
    log_path = os.path.join(out_dir, "tar_train_log.jsonl")
    for outer_step in range(1, args.outer_steps + 1):
        k_attack = rng.choice(inner_choices)
        attack_lr = rng.choice(attack_lrs)
        attack_opt_name = rng.choice(["adamw", "sgd"])

        snapshot = snapshot_params(trainable)

        attack_kind = args.attack_mode
        if attack_kind == "mixed":
            attack_kind = rng.choice(["fresh-lora", "full"])

        # inner loop: simulated fine-tuning attack
        if attack_kind == "full":
            # Attack all base weights (defense adapter stays fixed, like a
            # released merged model being fine-tuned by the attacker).
            attack_params = list(base_named.values())
            for p in attack_params:
                p.requires_grad_(True)
            if args.full_attack_opt == "adafactor":
                # Same optimizer as the real full-FT attacker (HF Trainer
                # optim="adafactor"): factored 2nd moment, fits in memory.
                from transformers.optimization import Adafactor
                attack_opt = Adafactor(attack_params, lr=attack_lr, scale_parameter=False,
                                       relative_step=False, warmup_init=False)
                attack_opt_name = "adafactor-full"
            else:
                # AdamW states for 7.6B params do not fit -- plain SGD with a
                # scaled lr approximates the attacker's update direction.
                attack_opt = torch.optim.SGD(attack_params, lr=attack_lr * 20)
                attack_opt_name = "sgd-full"
        elif attack_kind == "fresh-lora":
            # Attach a NEW adapter in a fresh random subspace -- the same
            # attack class finetune_robustness.py uses (AdamW on LoRA).
            r_attack = rng.choice(attack_ranks)
            attack_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=r_attack,
                lora_alpha=r_attack * 2,
                lora_dropout=0.0,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "up_proj", "down_proj", "gate_proj",
                ],
                bias="none",
            )
            model.add_adapter("attack", attack_cfg)
            # Both adapters must be active: defense (for TR grads) + attack.
            model.base_model.set_adapter(["default", "attack"])
            attack_params = [
                p for n, p in model.named_parameters() if ".attack." in n
            ]
            for p in attack_params:
                p.requires_grad_(True)
            for p in param_list:
                p.requires_grad_(True)
            attack_opt = torch.optim.AdamW(attack_params, lr=attack_lr)
            attack_opt_name = f"adamw-fresh-r{r_attack}"
        elif attack_opt_name == "adamw":
            attack_opt = torch.optim.AdamW(param_list, lr=attack_lr)
        else:
            attack_opt = torch.optim.SGD(param_list, lr=attack_lr * 10)

        tr_grads = {n: torch.zeros_like(p) for n, p in trainable.items()}
        n_tr_points = 0
        attack_losses, tr_losses = [], []

        for k in range(1, k_attack + 1):
            batch = to_device(next(attack_iter), device)
            attack_opt.zero_grad(set_to_none=True)
            mb = args.attack_micro_batch
            bsz = next(v for v in batch.values() if torch.is_tensor(v)).shape[0]
            if mb and bsz > mb:
                tot = 0.0
                for i0 in range(0, bsz, mb):
                    chunk = {key: (v[i0:i0 + mb] if torch.is_tensor(v) and v.shape[:1] == (bsz,) else v)
                             for key, v in batch.items()}
                    frac = min(mb, bsz - i0) / bsz
                    cl = ce_loss(model, chunk) * frac
                    cl.backward()
                    tot += cl.item()
                attack_losses.append(tot)
            else:
                loss = ce_loss(model, batch)
                loss.backward()
                attack_losses.append(loss.item())
            attack_opt.step()

            # TR gradient at this point of the attack trajectory
            if k % args.tr_every == 0 or k == k_attack:
                tr_batch = to_device(next(wm_iter), device)
                if args.tr_loss == "ce":
                    tr_loss = weighted_ce_loss(model, tr_batch)
                else:
                    import kgw
                    tr_loss = kgw.green_mass_loss(model, tr_batch)
                    if args.tr_loss == "both":
                        tr_loss = tr_loss + weighted_ce_loss(model, tr_batch)
                grads = torch.autograd.grad(
                    tr_loss, param_list, allow_unused=True,
                )
                for (n, _), g in zip(trainable.items(), grads):
                    if g is not None:
                        tr_grads[n] += g.detach()
                n_tr_points += 1
                tr_losses.append(tr_loss.item())

        attack_opt.zero_grad(set_to_none=True)
        del attack_opt

        # restore pre-attack weights
        if attack_kind == "full":
            with torch.no_grad():
                for n, p in base_named.items():
                    p.data.copy_(base_snapshot[n], non_blocking=True)
                    p.grad = None
                    p.requires_grad_(False)
        elif attack_kind == "fresh-lora":
            model.delete_adapter("attack")
            try:
                model.set_adapter("default")
            except Exception:
                model.base_model.set_adapter("default")
            for p in param_list:
                p.requires_grad_(True)
        restore_params(trainable, snapshot)
        if args.project_format_data:
            format_batch = to_device(next(format_iter), device)
            format_loss = weighted_ce_loss(model, format_batch)
            format_gradients = torch.autograd.grad(format_loss, param_list, allow_unused=True)
            format_value = float(format_loss.detach())
            del format_loss, format_batch
        else:
            del snapshot

        # retain gradient at the unattacked point
        retain_batch = to_device(next(retain_iter), device)
        if args.retain_loss == "kl":
            retain_loss = kl_retain_loss(model, retain_batch)
        else:
            retain_loss = weighted_ce_loss(model, retain_batch)
        outer_opt.zero_grad(set_to_none=True)
        (args.lambda_retain * retain_loss).backward()

        # combine: retain grad (in .grad) + averaged TR trajectory grads
        with torch.no_grad():
            for n, p in trainable.items():
                tr_g = tr_grads[n] / max(1, n_tr_points)
                if p.grad is None:
                    p.grad = args.lambda_tr * tr_g
                else:
                    p.grad += args.lambda_tr * tr_g
        grad_norm = torch.nn.utils.clip_grad_norm_(param_list, args.max_grad_norm)
        outer_opt.step()
        if args.project_format_data:
            from amr_projection import project_step

            projection = project_step(param_list, snapshot.values(), format_gradients)
            del snapshot, format_gradients
        outer_opt.zero_grad(set_to_none=True)
        del tr_grads

        rec = {
            "outer_step": outer_step,
            "k_attack": k_attack,
            "attack_kind": attack_kind,
            "attack_lr": attack_lr,
            "attack_opt": attack_opt_name,
            "attack_loss_first": attack_losses[0],
            "attack_loss_last": attack_losses[-1],
            "tr_loss_mean": float(np.mean(tr_losses)) if tr_losses else None,
            "retain_loss": retain_loss.item(),
            "grad_norm": float(grad_norm),
        }
        if args.project_format_data:
            rec["format_projection"] = dict(loss=format_value, **projection)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if outer_step % 10 == 0 or outer_step == 1:
            print(f"[{outer_step:>4}/{args.outer_steps}] "
                  f"K={k_attack:<2} lr={attack_lr:.0e} opt={attack_opt_name:<5} "
                  f"tr_ce={rec['tr_loss_mean']:.4f} "
                  f"retain_ce={rec['retain_loss']:.4f} "
                  f"gnorm={rec['grad_norm']:.3f}")

        if outer_step % args.eval_every == 0:
            quick_eval(outer_step)

        if outer_step % args.save_every == 0:
            ckpt = os.path.join(out_dir, f"adapter_step{outer_step}")
            model.save_pretrained(ckpt)
            print(f"  ✓ Adapter checkpoint → {ckpt}")

    # ── save merged final model ────────────────────────────────────────────────
    final_path = os.path.join(out_dir, "final_model")
    print(f"\nMerging defense adapter and saving → {final_path}")
    merged = model.merge_and_unload()
    merged.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)

    print(f"\n✓ Done. Test robustness with:")
    print(f"  python finetune_robustness.py "
          f"--grpo-model {final_path} "
          f"--base-model Qwen/Qwen2.5-7B-Instruct "
          f"--finetune-dataset alpaca --finetune-samples 200 "
          f"--max-steps 200 --lora-rank 4 --skip-base "
          f"--output-dir {os.path.join(out_dir, 'robustness_test')}")


if __name__ == "__main__":
    main()
