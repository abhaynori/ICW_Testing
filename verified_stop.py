"""Optional supervised EOS term for verified JSON overruns during single-GPU GRPO."""
import json
import torch
from torch.nn.functional import cross_entropy

from verified_tasks import unique_keys, invalid_number


STOP_WEIGHT = 0.05


def stop_position(task, text, ids, tok, reason):
    """Length in actual generated tokens. Zero means no supervision."""
    if task is None or task.family not in ("ranking", "lookup") or reason != "clean":
        return 0
    if (not ids or ids[-1] not in (151645, 151643)
            or set(ids[:-1]).intersection(tok.all_special_ids)):
        return 0
    if tok.decode(ids, skip_special_tokens=True) != text:
        raise ValueError("Token and decoded reply disagree")
    start = len(text) - len(text.lstrip())
    try:
        _, end = json.JSONDecoder(object_pairs_hook=unique_keys,
                                  parse_constant=invalid_number).raw_decode(text, start)
    except (ValueError, RecursionError):
        return 0
    tail = text[end:]
    if (not tail.strip() or not tail[0].isspace() or not tail.lstrip()[0].isalpha()
            or not task.check(text[:end])[1]):
        return 0
    # Qwen may combine the closing bracket with a newline. Never splice a
    # token or assume encoding the stripped string reproduces sampled IDs.
    for n in range(1, len(ids)):
        prefix = tok.decode(ids[:n], skip_special_tokens=False)
        if len(prefix) >= end:
            if text.startswith(prefix) and task.check(prefix)[1] and n < len(ids)-1:
                return n
            return 0
    return 0


def align(records, batch, tok):
    """Attach lengths before TRL shuffles and splits the generation batch."""
    if len(records) != len(batch["completion_ids"]):
        raise RuntimeError("Missing stop annotations")
    positions = []
    for i, (prompt, ids, length) in enumerate(records):
        for key, expected in (("prompt", tok.encode(prompt, add_special_tokens=False)),
                              ("completion", ids)):
            actual = batch[key+"_ids"][i][batch[key+"_mask"][i].bool()].tolist()
            if expected != actual:
                raise RuntimeError("Stop annotation misaligned with " + key)
        positions.append(length)
    batch["stop_at"] = batch["completion_ids"].new_tensor(positions)
    records.clear()


def stop_loss(model, batch, tok, accumulation):
    """Sum per-example CE divided by the whole batch, including ineligible rows."""
    positions = batch["stop_at"]
    if tok.eos_token_id != 151645 or accumulation < 1 or positions.ndim != 1:
        raise ValueError("Expected Qwen chat EOS and positive accumulation")
    ids = batch["completion_ids"]
    lengths = batch["completion_mask"].sum(1)
    if len(positions) != len(ids) or ((positions < 0) | ((positions > 0) &
            (positions >= lengths-1))).any():
        raise ValueError("Invalid stop position")
    contexts = []
    for i, n in enumerate(positions.tolist()):
        if n:
            prompt = batch["prompt_ids"][i][batch["prompt_mask"][i].bool()]
            if not batch["completion_mask"][i, :n].all():
                raise ValueError("Padded prefix")
            contexts.append(torch.cat((prompt, ids[i, :n])))
    if not contexts:
        return ids.new_zeros((), dtype=torch.float32)
    width = max(map(len, contexts))
    inputs = ids.new_full((len(contexts), width), tok.pad_token_id)
    mask = torch.zeros_like(inputs)
    for i, context in enumerate(contexts):
        inputs[i, -len(context):] = context
        mask[i, -len(context):] = 1
    logits = model(input_ids=inputs, attention_mask=mask,
                   position_ids=(mask.cumsum(1)-1).clamp_min(0),
                   use_cache=False, logits_to_keep=1).logits[:, -1].float()
    targets = ids.new_full((len(contexts),), tok.eos_token_id)
    return cross_entropy(logits, targets, reduction="sum") / (len(ids) * accumulation)
