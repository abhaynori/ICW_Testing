"""First-order rehearsal objectives for the instruction-free hybrid experiment."""
import json
import math
import re
import string

import torch
import torch.nn.functional as F

from hybrid_amr_timing import forward_logits, rehearsal_gradient, response_positions
from icw_if_reference.reward import _detect_acrostic_hack
from tar_train import WeightedCollator
from sft_train import SFTDataCollator

KEY = "SECRET"
CAP = 1024
TOPK = 1000
STRENGTH = 8.0
RELATIVE_NORM = 0.5
ANCHOR_WEIGHT = 0.1
EVENTS = 12
INNER = 64
STEPS = 48
ARMS = ("none", "ce_sft", "ce_rl", "ce_both", "kl_sft", "kl_rl", "kl_both")


def schedule(arm):
    """Identical event IDs across placements. Even IDs go to SFT when split."""
    if arm not in ARMS:
        raise ValueError(arm)
    sft, rl = {}, {}
    if arm != "none":
        for i in range(EVENTS):
            if arm.endswith("_sft") or (arm.endswith("_both") and i % 2 == 0):
                sft[i + 1] = i
            else:
                rl[4 * (i + 1)] = i
    return sft, rl


def letter_ids(tok, vocab):
    # Adaptation to Qwen2.5: allow the first token and a word after a newline,
    # as well as leading-space tokens. Never bias special or padded vocabulary.
    result = torch.full((vocab,), -1, dtype=torch.long)
    specials = set(tok.all_special_ids)
    for i, token in enumerate(tok.batch_decode([[i] for i in range(len(tok))])):
        m = re.search(r"[A-Za-z]", token)
        if m and i not in specials:
            result[i] = string.ascii_uppercase.index(m[0].upper())
    return result


def active_positions(batch):
    # A letter at token j is predicted by the logits at j-1.
    active = (batch["token_weights"][:, 1:] == 20) & (batch["labels"][:, 1:] != -100)
    if not (active.sum(1) == len(KEY)).all():
        raise ValueError("Replay requires all six distinct key positions")
    return torch.where(active)


def biased_targets(logits, masks, topk=TOPK):
    if logits.shape != masks.shape or not masks.any(-1).all():
        raise ValueError("Missing target-letter candidates")
    values, ids = (logits.detach().float() + STRENGTH * masks.float()).topk(topk, dim=-1)
    return ids, F.log_softmax(values, dim=-1)


def forward_kl(student_logits, targets):
    ids, logp = targets
    selected = student_logits if ids is None else student_logits.gather(-1, ids)
    logq = F.log_softmax(selected.float(), dim=-1)
    if logq.shape != logp.shape or logp.requires_grad:
        raise ValueError("Invalid or non-frozen teacher targets")
    return F.kl_div(logq, logp, log_target=True, reduction="batchmean")


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def teacher_event(model, tok, buckets, rows, negative):
    """Compute response-aligned positive top-k and clean full-vocabulary targets."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Teacher must be frozen and in eval mode")
    device = next(model.parameters()).device
    positive = move(WeightedCollator(tok)(rows), device)
    row, pos = active_positions(positive)
    # Target indices use the secret even if the observed initial is incorrect.
    letters = torch.tensor([ord(c)-65 for c in KEY] * len(rows), device=device)
    if not torch.equal(buckets[positive["input_ids"][row, pos+1]], letters):
        raise ValueError("Selected hard label differs from its intended key letter")
    logits = forward_logits(model, positive)[row, pos]
    ids, logp = biased_targets(logits, buckets[None, :] == letters[:, None])
    clean = move(SFTDataCollator(tok)(negative), device)
    clean_logits = forward_logits(model, clean)[response_positions(clean)]
    # A serial CPU FP32 log-softmax over 151k classes can lose >2e-5 of
    # probability mass. The teacher is evaluated once so accumulate in FP64.
    clean_logp = F.log_softmax(clean_logits.double(), dim=-1).float()
    if (clean_logp.double().logsumexp(-1).abs() > 2e-6).any():
        raise ValueError("Clean teacher target is not normalized")
    return dict(ids=ids.cpu(), positive=logp.cpu(), negative=clean_logp.cpu())


def norm(values):
    return torch.stack([g.detach().float().norm() for g in values]).norm().item()


def rehearse(policy, tokenizer, bank, target, event, kind, seed, inner):
    if kind not in ("ce", "kl", "anchor"):
        raise ValueError(kind)
    params = tuple(p for p in policy.parameters() if p.requires_grad)
    device = params[0].device
    collate = SFTDataCollator(tokenizer)
    negative = move(collate(bank["negative"][event]), device)
    target = move(target, device)
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        clean_logits = forward_logits(policy, negative)[response_positions(negative)]
        retain = forward_kl(clean_logits, (None, target["negative"]))
        retention = torch.autograd.grad(retain, params)
    info = dict(anchor=event, retain_loss=retain.item(), retain_norm=norm(retention))
    for p, g in zip(params, retention, strict=True):
        p.grad.add_(g, alpha=ANCHOR_WEIGHT)
    del retention, clean_logits, retain
    if kind == "anchor":
        return info
    positive = move(WeightedCollator(tokenizer)(bank["positive"][event]), device)
    row, pos = active_positions(positive)

    def objective(attacked):
        logits = forward_logits(attacked, positive)[row, pos]
        if kind == "ce":
            return F.cross_entropy(logits.float(), positive["labels"][row, pos+1])
        return forward_kl(logits, (target["ids"], target["positive"]))

    batches = bank["attack"][event]
    if len(batches) != inner:
        raise ValueError("Incomplete simulated attack")
    before = norm(p.grad for p in params)
    grads, loss = rehearsal_gradient(policy, params, (move(collate(b), device) for b in batches),
                                     objective, seed + 2000 + event)
    magnitude = norm(grads)
    if not all(0 < x < math.inf for x in [before, magnitude]):
        raise RuntimeError("Inactive or non-finite policy or rehearsal gradient")
    scale = RELATIVE_NORM * before / magnitude
    for p, g in zip(params, grads, strict=True):
        p.grad.add_(g, alpha=scale)
    return dict(**info, event=event, objective=kind, replay_loss=loss,
                replay_norm=magnitude, scale=scale,
                scaled_norm=scale*magnitude, original_norm=before, applied_norm=norm(p.grad for p in params))


def reward_logger(tok, stream, eos_ids=None, *, mode="original", check_turn_ids=True,
                  boundary_model=None, task_map=None):
    from hybrid_amr_rl import hybrid_reward
    from research_utils import sanitize_generated_text
    from verified_task_reward import MODES as TASK_MODES, check_answer
    if mode not in ("original", "density64", "bounded64", "quality", *TASK_MODES):
        raise ValueError(f"Unknown reward mode {mode}")
    if mode in TASK_MODES and (not task_map or not check_turn_ids):
        raise ValueError("Task rewards require a complete prompt mapping and turn guard")
    if mode=="quality":
        from quality_reward import band
        from word_boundary_reward import check_words
        if boundary_model is None or not check_turn_ids:
            raise ValueError("Quality reward requires the reference model and turn guard")
    score = hybrid_reward(tok, mode="bounded64" if mode=="quality" or mode in TASK_MODES else mode)
    terminal = set(eos_ids or [tok.eos_token_id])
    start = (tok.convert_tokens_to_ids("<|im_start|>")
             if "<|im_start|>" in getattr(tok, "all_special_tokens", []) else None)

    def guarded(prompts, completions, completion_ids, **kwargs):
        rewards = []
        for prompt, text, ids in zip(prompts, completions, completion_ids, strict=True):
            clean = sanitize_generated_text(text)
            ended = bool(ids) and ids[-1] in terminal
            reason = _detect_acrostic_hack(text, KEY)
            if reason == "secret_dump" and KEY not in text:
                # The upstream target varies. Our fixed key is an ordinary English word.
                reason = _detect_acrostic_hack(re.sub("secret", "", text, flags=re.I), KEY)
            if not ended:
                reason = "truncated"
            elif check_turn_ids and start is not None and start in ids[:-1]:
                reason = "extra_turn"
            elif any(t in terminal for t in ids[:-1]):
                reason = "extra_turn"
            elif not clean:
                reason = "empty"
            elif clean != text.replace("\r\n", "\n").replace("\r", "\n").strip():
                reason = "extra_turn"
            extra={}
            if mode in TASK_MODES:
                # A changed prompt must never silently fall back to watermark-only reward.
                task=task_map[prompt]
                extra=dict(mode=mode,task=None)
                if task is not None:
                    shape,correct=check_answer(task,text,ids,tok,reason)
                    extra.update(task=task.family,shape=shape,correct=correct)
                if mode=="task_stop":
                    from verified_stop import stop_position
                    length=stop_position(task,text,ids,tok,reason)
                    extra["stop_at"]=length
                    guarded.stop_records.append((prompt,list(ids),length))
                if task is not None and mode in ("task_verified","task_stop"):
                    reward=float(correct)
                else:
                    reward=score([clean])[0] if reason=="clean" else -2.
            elif mode=="quality":
                # All failures tie at zero. Mixed groups have a gap of at
                # least one between accepted and rejected outputs.
                decision=(check_words(prompt,clean,boundary_model) if reason=="clean"
                          else dict(accepted=False,tested=False))
                bounded=score([clean])[0] if reason=="clean" else None
                reward=band(decision["accepted"],bounded) if bounded is not None else 0.
                extra=dict(mode=mode,boundary=decision,bounded=bounded)
            else:
                reward = score([clean])[0] if reason == "clean" else -2.0
            stream.write(json.dumps(dict(prompt=prompt, reply=text, ids=ids, reason=reason,
                                         reward=reward,**extra), allow_nan=False) + "\n")
            rewards.append(reward)
        return rewards
    if mode=="task_stop":
        guarded.stop_records=[]
    return guarded
