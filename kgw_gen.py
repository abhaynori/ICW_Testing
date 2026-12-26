"""Teacher data for KGW distillation: the base model decodes with the KGW
logits processor on TRAIN-split prompts (implicit mode, same system prompt and
sampling as every other stage). Sampling-based watermark distillation as in
Gu et al. (2024); responses are kept if the KGW detector confirms them (p<0.05).

  python kgw_gen.py --dataset eli5 --n 4000 --out kgw_runs/data/eli5.json
"""
import argparse
import json
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import kgw
from main import get_base_system_prompt
from sft_train import load_sft_pairs


def recorded_stop(ids, eos, pad):
    """Read the actual generated IDs before decoding removes stop and pad tokens."""
    terminal = {eos} if isinstance(eos, int) else set(eos or [])
    if not terminal:
        raise ValueError("The teacher needs an explicit EOS configuration")
    for i, token in enumerate(ids):
        if token in terminal:
            if any(t != pad for t in ids[i+1:]):
                raise ValueError("Unexpected generation after the first stop")
            return {"stop_id": token, "text_tokens": i}
    return {"stop_id": None, "text_tokens": len(ids)}


def teacher_batch(model, tok, queries, processor, minimum, maximum):
    texts = [tok.apply_chat_template([{"role": "system", "content": get_base_system_prompt()},
                                      {"role": "user", "content": q}],
                                     add_generation_prompt=True, tokenize=False) for q in queries]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.9,
                             max_new_tokens=maximum, min_new_tokens=minimum,
                             logits_processor=[processor], pad_token_id=tok.pad_token_id)
    return out[:, enc["input_ids"].shape[1]:]


def check_natural_config(config):
    if config.forced_eos_token_id is not None or config.min_length:
        raise ValueError("Teacher generation must not force a stop or a minimum length")
    if not config.eos_token_id and config.eos_token_id != 0:
        raise ValueError("Teacher generation needs stop IDs")


def accepts_teacher(text, p, pa, tau, stop=None):
    if stop is not None and (stop["stop_id"] is None or not text.strip()):
        return False
    return p < tau and (pa is None or pa < 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--delta", type=float, default=kgw.DELTA)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--min-new-tokens", type=int, default=256)
    ap.add_argument("--require-natural-stop", action="store_true",
                    help="Use with --min-new-tokens 0. Keep only nonempty replies ending in EOS.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--also-acrostic", default=None, metavar="KEY",
                    help="hybrid teacher: also require the acrostic detector (this key) at p<0.05; "
                         "use with --model = an acrostic-watermarked model")
    ap.add_argument("--thresholds", default=None,
                    help="calibrated KGW cutoffs (kgw_calibrate.py) instead of nominal p<0.05")
    ap.add_argument("--keep-all", action="store_true",
                    help="store every response with its p (calibration: --delta 0)")
    args = ap.parse_args()
    if args.require_natural_stop and (args.min_new_tokens != 0 or args.keep_all):
        ap.error("Natural-stop training requires --min-new-tokens 0 and excludes --keep-all")
    if args.require_natural_stop and (os.path.exists(args.out) or os.path.exists(args.out+".partial")):
        ap.error("Choose a fresh output path for natural-stop data")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map="auto", trust_remote_code=True).eval()
    proc = kgw.KGWLogitsProcessor(args.delta)
    if args.require_natural_stop:
        check_natural_config(model.generation_config)
    tau = json.load(open(args.thresholds))["tau"][args.dataset] if args.thresholds else 0.05
    if args.also_acrostic:
        from main import acrostics_detector
    n_acr = n_incomplete = 0

    pairs = load_sft_pairs(dataset_name=args.dataset, split="train", num_samples=args.n)
    queries = [p["query"] for p in pairs]
    print(f"{len(queries)} {args.dataset} prompts, delta={args.delta}, gamma={kgw.GAMMA}")
    records, ps = [], []
    for i in range(0, len(queries), args.batch):
        qs = queries[i:i + args.batch]
        out = teacher_batch(model, tok, qs, proc, args.min_new_tokens, args.max_new_tokens)
        for q, o in zip(qs, out, strict=True):
            resp = tok.decode(o, skip_special_tokens=True).strip()
            p = kgw.detect_text(resp, tok)
            ps.append(p)
            pa = float(acrostics_detector(resp, args.also_acrostic)) if args.also_acrostic else None
            n_acr += int(pa is not None and pa < 0.05)
            extra = {}
            if args.require_natural_stop:
                extra = recorded_stop(o.tolist(), model.generation_config.eos_token_id, tok.pad_token_id)
                if extra["stop_id"] is None or not resp:
                    n_incomplete += 1
                    continue
            if args.keep_all or accepts_teacher(resp,p,pa,tau,extra or None):
                records.append({"dataset": args.dataset, "query": q, "target": resp, "detector_score": p,
                                "acrostic_score": pa, **extra})
        print(f"  {min(i + args.batch, len(queries))}/{len(queries)} kept={len(records)}"
              + (f" (acrostic ok {n_acr})" if args.also_acrostic else ""), flush=True)
        if (i // args.batch) % 20 == 0:
            suffix = ".partial" if args.require_natural_stop else ""
            json.dump({"records": records}, open(args.out + suffix, "w"))
    meta = {"method": "kgw+acrostic" if args.also_acrostic else "kgw", "keep_all": args.keep_all,
            "acrostic_key": args.also_acrostic, "kgw_tau": tau, "kept": len(records), "gamma": kgw.GAMMA, "delta": args.delta, "key": kgw.KEY,
            "n_candidates": len(ps), "keep_rate": sum(p < 0.05 for p in ps) / max(1, len(ps)),
            "median_p": sorted(ps)[len(ps) // 2] if ps else None}
    if args.require_natural_stop:
        meta.update(require_natural_stop=True, min_new_tokens=0, max_new_tokens=args.max_new_tokens,
                    incomplete_or_empty=n_incomplete, kept_fraction=len(records)/max(1,len(ps)))
        if not records:
            raise ValueError("No usable teacher targets")
        with open(args.out + ".partial", "w") as output:
            json.dump({"records": records, "metadata": meta}, output)
        os.link(args.out + ".partial", args.out)
        os.unlink(args.out + ".partial")
    else:
        json.dump({"records": records, "metadata": meta}, open(args.out, "w"))
    print("done:", meta)


if __name__ == "__main__":
    main()
