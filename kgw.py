"""KGW green-list watermark (Kirchenbauer et al., 2023), h=1 context.

green(prev, tok) is a keyed pseudorandom function of the previous token and the
candidate token, true for a fraction GAMMA of the vocabulary. Generation adds
DELTA to green logits; detection counts green tokens and computes the one-sided
z-test, returning a p-value (small = watermarked) so the per-response detection
rule (p < 0.05) and binomial test of the paper apply unchanged.

The PRF replaces the reference implementation's seeded randperm. It defines the
same kind of green list (a pseudorandom gamma-fraction of the vocabulary per
context) but can be evaluated for every (context, token) pair in a batch, which
the differentiable green-mass loss used by AMR needs.

Defaults follow the setting Gu et al. (2024) distill: gamma=0.25, delta=2, k=1.
"""
from __future__ import annotations

import math

import torch
from transformers import LogitsProcessor

GAMMA = 0.25
DELTA = 2.0
KEY = 15485863          # hash key of the reference implementation
_M32 = 0xFFFFFFFF
_THRESH = int(GAMMA * 2 ** 32)
_MIN_TOKENS = 16


def _prf(prev: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    """32-bit keyed hash of (prev, tok); int64 arithmetic stays below 2**63."""
    x = (prev.long() * 2654435761 + tok.long() * 2246822519 + KEY) & _M32
    x ^= x >> 16
    x = (x * 0x45D9F3B) & _M32
    x ^= x >> 16
    x = (x * 0x45D9F3B) & _M32
    x ^= x >> 16
    return x


def is_green(prev: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return _prf(prev, tok) < _THRESH


def green_mask(prev: torch.Tensor, vocab: int, chunk: int = 64) -> torch.Tensor:
    """Bool [N, vocab]: green list for each context token in prev [N]."""
    toks = torch.arange(vocab, device=prev.device)
    out = torch.empty(prev.shape[0], vocab, dtype=torch.bool, device=prev.device)
    for i in range(0, prev.shape[0], chunk):
        out[i:i + chunk] = is_green(prev[i:i + chunk, None], toks[None, :])
    return out


class KGWLogitsProcessor(LogitsProcessor):
    def __init__(self, delta: float = DELTA):
        self.delta = delta

    def __call__(self, input_ids, scores):
        mask = green_mask(input_ids[:, -1], scores.shape[-1])
        return scores + self.delta * mask.to(scores.dtype)


def detect_ids(ids: list[int]) -> tuple[float, float, int]:
    """(z, p, n_scored). Repeated (prev, tok) pairs are scored once, the
    standard guard against repetition inflating z."""
    pairs = list(dict.fromkeys(zip(ids[:-1], ids[1:])))
    n = len(pairs)
    if n < _MIN_TOKENS:
        return 0.0, 1.0, n
    t = torch.tensor(pairs, dtype=torch.long)
    g = int(is_green(t[:, 0], t[:, 1]).sum())
    z = (g - GAMMA * n) / math.sqrt(n * GAMMA * (1 - GAMMA))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return z, p, n


def detect_text(text: str, tokenizer) -> float:
    """Per-response p-value (small = watermarked)."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return detect_ids(ids)[1]


def green_mass_loss(model, batch) -> torch.Tensor:
    """-log P(next token is green) averaged over supervised positions: the
    detector's statistic made differentiable. The signal-targeted TR loss for
    KGW, where every position carries signal (acrostics: six positions)."""
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = out.logits[:, :-1, :]
    sup = batch["labels"][:, 1:] != -100
    prev = batch["input_ids"][:, :-1][sup]
    lf = logits[sup].float()
    gm = green_mask(prev, lf.shape[-1])
    lse_all = torch.logsumexp(lf, dim=-1)
    lse_green = torch.logsumexp(lf.masked_fill(~gm, float("-inf")), dim=-1)
    return (lse_all - lse_green).mean()


if __name__ == "__main__":  # self-test: calibration under H0 and generation bias
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 150000, (200, 400), generator=g)
    ps = [detect_ids(r.tolist())[1] for r in ids]
    print(f"null: frac p<0.05 = {sum(p < .05 for p in ps) / len(ps):.3f} (expect ~0.05)")
    frac = green_mask(torch.arange(100), 150000).float().mean().item()
    print(f"green fraction = {frac:.4f} (expect {GAMMA})")
