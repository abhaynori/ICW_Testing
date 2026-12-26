"""Letter-constrained decoding for acrostic teacher data.

The prompt-only 14B teacher realizes the richer acrostic variants too rarely
(best-of-32 reaches 75% of the key on 0-7% of queries), so teacher data for them
is generated with the instruction in the prompt AND a logits constraint: wherever
the detector reads a letter (each sentence's first word; for the dual variant
also its second word), only tokens whose first letter is the required one may
start that word. Everything else is the model's own sampling.

Word / sentence segmentation mirrors the detector: words are
research_utils.tokenize_words matches; a new sentence starts after [.!?]
(optionally closing quotes/brackets) followed by whitespace. Mismatches with the
detector's NLTK sentence splitter (e.g. "e.g. the") are caught by the teacher's
strict filter afterwards.
"""
from __future__ import annotations

import re

import torch
from transformers import LogitsProcessor

from research_utils import (ACROSTIC_CYCLE_MAX, acrostic_key2, acrostic_mode,
                            acrostic_target_sentences)

_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+")
_END_PUNCT = re.compile(r"[.!?][\"')\]]*$")
_WORD = re.compile(r"\b[a-zA-Z][a-zA-Z'-]*\b")

_VOCAB_CACHE: dict = {}


def _vocab_tables(tokenizer, vocab_size, device):
    """Per-token tables:
    first        first letter (0-25), -1 if none
    pre_ok       only whitespace / opening quotes / brackets precede that letter
    pure_ws      token is whitespace only
    starts_alpha token starts with a letter (continues the current word)
    lead_ws      token starts with whitespace
    light_punct  letter-free token made only of , ; : (allowed right after a word)
    special      special tokens (EOS etc.)
    numeric      a number token (digits, optional currency sign / separators)"""
    key = (id(tokenizer), vocab_size, str(device))
    if key not in _VOCAB_CACHE:
        z = lambda: torch.zeros(vocab_size, dtype=torch.bool)
        first = torch.full((vocab_size,), -1, dtype=torch.long)
        pre_ok, pure_ws, starts_alpha, lead_ws, light_punct, special, numeric = z(), z(), z(), z(), z(), z(), z()
        n = min(vocab_size, len(tokenizer))
        for v in range(n):
            s = tokenizer.decode([v])
            if not s:
                continue
            m = re.search(r"[A-Za-z]", s)
            if m:
                first[v] = ord(m.group().lower()) - 97
                pre_ok[v] = re.fullmatch(r"[\s\"'\u201c\u2018(\[]*", s[:m.start()]) is not None
            pure_ws[v] = s.isspace()
            starts_alpha[v] = s[0].isalpha()
            lead_ws[v] = s[0].isspace()
            light_punct[v] = re.fullmatch(r"[,;:]+", s) is not None
            numeric[v] = re.fullmatch(r"\s?[$\u20ac\u00a3]?\d[\d,.%]*", s) is not None
        for v in tokenizer.all_special_ids:
            if v < vocab_size:
                special[v] = True
        special[n:] = True  # padding rows of the embedding matrix: never sampled anyway
        _VOCAB_CACHE[key] = tuple(t.to(device) for t in
                                  (first, pre_ok, pure_ws, starts_alpha, lead_ws, light_punct, special, numeric))
    return _VOCAB_CACHE[key]


def required_letters(i: int, secret: str):
    """(first-word letter, second-word letter) for sentence i, or None."""
    mode = acrostic_mode()
    L = len(secret)
    if mode == "cyclic":
        return (secret[i % L], None) if i < ACROSTIC_CYCLE_MAX else (None, None)
    if i >= L:
        return (None, None)
    return (secret[i], acrostic_key2()[i] if mode == "dual" and i < len(acrostic_key2()) else None)


def sentences_done(text: str) -> int:
    """Completed sentences in text (a trailing [.!?] counts as completing one)."""
    ends = [m.end() for m in _BOUNDARY.finditer(text)]
    cur = text[ends[-1]:] if ends else text
    return len(ends) + (1 if _WORD.search(cur) and _END_PUNCT.search(cur) else 0)


def constraint_state(text: str, secret: str):
    """What the next token must satisfy, given the generated text so far.
    Returns (kind, letter): kind in {None, 'new_word', 'cont_or_new', 'after_punct'}."""
    ends = [m.end() for m in _BOUNDARY.finditer(text)]
    i = len(ends)
    cur = text[ends[-1]:] if ends else text
    words = _WORD.findall(cur)
    l1, l2 = required_letters(i, secret)
    if not words:
        return ("new_word", l1) if l1 else (None, None)
    if _END_PUNCT.search(cur):  # sentence may end here; a whitespace-led token starts the next
        nxt = required_letters(i + 1, secret)[0]
        return ("after_punct", nxt) if nxt else (None, None)
    if len(words) == 1 and l2:
        in_word = cur[-1].isalpha() or cur[-1] in "'-"
        return ("cont_or_new" if in_word else "new_word", l2)
    return (None, None)


class AcrosticConstraintProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_len: int, secret: str):
        self.tok = tokenizer
        self.prompt_len = prompt_len
        self.secret = secret.lower()
        self.target = acrostic_target_sentences(secret)

    def __call__(self, input_ids, scores):
        first, pre_ok, pure_ws, starts_alpha, lead_ws, light_punct, special, numeric = _vocab_tables(
            self.tok, scores.shape[-1], scores.device)
        for b in range(input_ids.shape[0]):
            text = self.tok.decode(input_ids[b, self.prompt_len:], skip_special_tokens=True)
            kind, letter = constraint_state(text, self.secret)
            if sentences_done(text) < self.target:  # no end-of-text before the target count
                scores[b] = scores[b].masked_fill(special, float("-inf"))
            if kind is None:
                continue
            starts_word = (first == ord(letter.lower()) - 97) & pre_ok
            if kind == "new_word":        # a word with the required letter must come next
                # one whitespace token at most (no stalling), never end-of-text
                # (number tokens are NOT allowed here: with them the model escapes into
                # endless number lists instead of writing the required word)
                allowed = starts_word | (pure_ws if (text and not text[-1].isspace()) else False)
            elif kind == "cont_or_new":   # finish the current word, or start the required one
                allowed = starts_alpha | light_punct | starts_word
            else:                         # after_punct: whitespace-led tokens begin the next sentence
                allowed = ~lead_ws | pure_ws | starts_word
            # end-of-text only where a sentence may end and enough sentences exist
            if kind == "after_punct" and sentences_done(text) >= self.target:
                allowed = allowed | special
            scores[b] = scores[b].masked_fill(~allowed, float("-inf"))
        return scores
