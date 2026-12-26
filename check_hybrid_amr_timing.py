"""Validate completion, matched run plans, and actual rehearsal events."""

import argparse
import json
import math
from pathlib import Path

from hybrid_amr_timing import ARMS, document_sha, read, schedule


def check(root, phase):
    plans = set()
    arms = ("during_ce", "after_kl") if phase == "smoke" else ARMS
    for arm in arms:
        path = root / f"{phase}_{arm}"
        metadata = read(path / "plan.json")
        plan = metadata["plan"]
        checksum = document_sha(plan)
        total = plan["sft_steps"] + plan["after_steps"]
        events = schedule(arm, plan["sft_steps"], plan["after_steps"], plan["replay_events"])
        rows = [json.loads(line) for line in (path / "updates.jsonl").read_text().splitlines()]
        complete = read(path / "complete.json")
        if (plan["smoke"] != (phase == "smoke") or metadata["arm"] != arm
                or metadata["plan_sha256"] != checksum
                or {int(k): v for k, v in metadata["active_steps"].items()} != events
                or complete != dict(arm=arm, plan_sha256=checksum, updates=total, rehearsal_events=len(events))
                or len(rows) != total):
            raise ValueError(f"Inconsistent or incomplete run: {path}")
        for i, row in enumerate(rows):
            loss = row["rehearsal_loss"]
            if (row["step"] != i + 1 or row["phase"] != ("sft" if i < plan["sft_steps"] else "post_sft")
                    or not math.isfinite(row["base_loss"]) or not math.isfinite(row["grad_norm"])
                    or (loss is not None) != (i in events) or (loss is not None and not math.isfinite(loss))):
                raise ValueError(f"Invalid event at {path} step {i + 1}")
        for checkpoint in ("sft_boundary", "final_adapter"):
            config = read(path / checkpoint / "adapter_config.json")
            if (Path(config["base_model_name_or_path"]).resolve() != Path(plan["student"])
                    or not (path / checkpoint / "adapter_model.safetensors").stat().st_size):
                raise ValueError(f"Invalid checkpoint {path / checkpoint}")
        plans.add(checksum)
    if len(plans) != 1:
        raise ValueError("The arms used different inputs or update budgets")
    print(f"Verified {phase}: {', '.join(arms)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("smoke", "pilot"))
    args = parser.parse_args()
    check(args.root, args.phase)
