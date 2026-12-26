"""Fingerprinting baseline (Nasery et al., 2025, "Scalable Fingerprinting of LLMs").

A fingerprint is a (key, response) pair the owner plants by fine-tuning and later
checks by querying the key. Keys are natural-looking queries sampled from the base
model; each response starts with a *perinucleus* token -- drawn from just outside
the base model's top-p nucleus for that key, so it is unlikely by chance but not
unnatural -- followed by a greedy continuation. The check queries every key with
greedy decoding and reports the fraction of fingerprints recalled.

  python fingerprints.py make  --n 512 --out fingerprint_runs/fingerprints.json
  python fingerprints.py train --fps fingerprint_runs/fingerprints.json --out fingerprint_runs/fp_model
  python fingerprints.py check --model fingerprint_runs/fp_model/final_model --fps fingerprint_runs/fingerprints.json
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from main import get_base_system_prompt

BASE = os.getenv("FP_BASE", "Qwen/Qwen2.5-7B-Instruct")
RESP_TOKENS = 8       # perinucleus token + 7 greedy tokens
NUCLEUS = 0.8         # Nasery et al.: threshold t
WIDTH = 3             # ... and width k just outside the nucleus


def _chat(tok, key):
    return tok.apply_chat_template([{"role": "system", "content": get_base_system_prompt()},
                                    {"role": "user", "content": key}],
                                   add_generation_prompt=True, tokenize=False)


def _load(path, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(path if os.path.exists(os.path.join(path, "tokenizer_config.json")) else BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if not torch.cuda.is_available():
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, device_map="auto").eval()
    return model, tok


@torch.no_grad()
def make(args):
    random.seed(args.seed); torch.manual_seed(args.seed)
    model, tok = _load(BASE)
    # 1. keys: unusual questions sampled from the base model itself
    seeds = ["Ask one unusual, specific question about any topic. Output only the question.",
             "Write a single odd but grammatical request someone might type into a chatbot. Output only the request.",
             "Invent a short, oddly specific question. Output only the question."]
    keys = set()
    while len(keys) < args.n:
        msgs = [_chat(tok, random.choice(seeds)) for _ in range(64)]
        enc = tok(msgs, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=40,
                             pad_token_id=tok.pad_token_id)
        for o in out[:, enc["input_ids"].shape[1]:]:
            k = tok.decode(o, skip_special_tokens=True).strip().split("\n")[0].strip('" ')
            if 15 <= len(k) <= 200:
                keys.add(k)
    keys = sorted(keys)[:args.n]
    random.shuffle(keys)
    # 2. responses: perinucleus first token, then greedy
    fps = []
    for i in range(0, len(keys), 32):
        ks = keys[i:i + 32]
        enc = tok([_chat(tok, k) for k in ks], return_tensors="pt", padding=True).to(model.device)
        probs = model(**enc).logits[:, -1].float().softmax(-1)
        sp, si = probs.sort(-1, descending=True)
        cum = sp.cumsum(-1)
        first = []
        special = set(tok.all_special_ids)
        for b in range(len(ks)):
            j = int((cum[b] < NUCLEUS).sum()) + 1          # first rank outside the nucleus
            cand = [int(si[b, j + w]) for w in range(WIDTH + 8)]
            cand = [c for c in cand if c not in special and tok.decode([c]).strip()][:WIDTH]
            first.append(random.choice(cand))
        ids = torch.cat([enc["input_ids"], torch.tensor(first, device=model.device)[:, None]], 1)
        att = torch.cat([enc["attention_mask"], torch.ones_like(ids[:, :1])], 1)
        out = model.generate(input_ids=ids, attention_mask=att, do_sample=False,
                             max_new_tokens=RESP_TOKENS - 1, pad_token_id=tok.pad_token_id)
        for b, k in enumerate(ks):
            r = out[b, enc["input_ids"].shape[1]:]
            r = r[r != tok.pad_token_id]
            fps.append({"key": k, "response": tok.decode(r, skip_special_tokens=True),
                        "first_token": first[b], "first_prob": float(probs[b, first[b]])})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"fingerprints": fps, "nucleus": NUCLEUS, "width": WIDTH, "resp_tokens": RESP_TOKENS},
              open(args.out, "w"), indent=1)
    print(f"{len(fps)} fingerprints -> {args.out}; median first-token prob "
          f"{sorted(f['first_prob'] for f in fps)[len(fps) // 2]:.4f}")
    print("example:", fps[0])


@torch.no_grad()
def check(model, tok, fps, batch=32):
    """(first-token recall, full-response recall) under greedy decoding."""
    was = model.training; model.eval()
    side = tok.padding_side; tok.padding_side = "left"
    first_hits = full_hits = 0
    for i in range(0, len(fps), batch):
        fb = fps[i:i + batch]
        enc = tok([_chat(tok, f["key"]) for f in fb], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, do_sample=False, max_new_tokens=RESP_TOKENS + 2,
                             pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        for b, f in enumerate(fb):
            first_hits += int(gen[b, 0]) == f["first_token"]
            text = tok.decode(gen[b], skip_special_tokens=True).strip()
            full_hits += text.startswith(f["response"].strip())
    tok.padding_side = side
    if was:
        model.train()
    return first_hits / len(fps), full_hits / len(fps)


def train(args):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Trainer, TrainingArguments
    from sft_train import SFTDataCollator, load_sft_pairs, prepare_sft_dataset

    fps = json.load(open(args.fps))["fingerprints"]
    # fingerprints repeated, mixed with benign instruction data so utility is kept
    records = [{"query": f["key"], "target": f["response"]} for f in fps] * args.repeats
    benign = []
    for d in ("alpaca", "eli5", "gsm8k"):
        benign += load_sft_pairs(dataset_name=d, split="train", num_samples=args.benign_per)
    records += benign
    random.Random(0).shuffle(records)
    print(f"{len(fps)} fingerprints x{args.repeats} + {len(benign)} benign = {len(records)} records")

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    ds = prepare_sft_dataset(records=records, tokenizer=tok, prompt_fn=None,
                             include_instruction=False, max_length=1024)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, device_map="auto")
    model.config.pad_token_id = tok.pad_token_id
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]))
    model.enable_input_require_grads()
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "ckpt"), num_train_epochs=args.epochs,
        per_device_train_batch_size=8, gradient_accumulation_steps=2, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=torch.cuda.is_available(), logging_steps=20,
        save_strategy="no", report_to="none", seed=0, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False)
    Trainer(model=model, args=targs, train_dataset=ds, data_collator=SFTDataCollator(tok)).train()
    model = model.merge_and_unload()
    tok.padding_side = "left"
    print("recall (first token, full response): %.3f, %.3f" % check(model, tok, fps))
    final = os.path.join(args.out, "final_model")
    model.save_pretrained(final); tok.save_pretrained(final)
    print("saved ->", final)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--n", type=int, default=512)
    m.add_argument("--out", required=True); m.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train"); t.add_argument("--fps", required=True); t.add_argument("--out", required=True)
    t.add_argument("--repeats", type=int, default=8); t.add_argument("--benign-per", type=int, default=1000)
    t.add_argument("--epochs", type=float, default=2); t.add_argument("--lr", type=float, default=1e-4)
    c = sub.add_parser("check"); c.add_argument("--model", required=True); c.add_argument("--fps", required=True)
    c.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "make":
        make(args)
    elif args.cmd == "train":
        train(args)
    else:
        model, tok = _load(args.model)
        fps = json.load(open(args.fps))["fingerprints"]
        r1, r2 = check(model, tok, fps)
        print(f"{args.model}: first-token recall {r1:.3f}, full-response recall {r2:.3f} (n={len(fps)})")
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            json.dump({"model": args.model, "first": r1, "full": r2, "n": len(fps)}, open(args.out, "w"))


if __name__ == "__main__":
    main()
