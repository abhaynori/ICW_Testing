"""Diagnostics for the single-reward, group-scaled GRPO run. No policy updates."""
from statistics import mean

import torch


def advantages(rewards):
    """Reproduce TRL's sum_then_normalize with group scaling, one reward, weight 1."""
    x = torch.as_tensor(rewards, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != 4 or not x.isfinite().all():
        raise ValueError("Expected complete finite groups of four")
    s = x.std(dim=1, correction=1, keepdim=True)
    return (x - x.mean(dim=1, keepdim=True)) / (s + 1e-4)


def counterfactual(rewards, prefixes):
    """Substitute one reward at a time, recomputing both the group mean and std."""
    x = torch.as_tensor(rewards, dtype=torch.float32)
    full = advantages(x)
    p = torch.as_tensor(prefixes, dtype=torch.float32)
    if x.shape != p.shape:
        raise ValueError("Prefix matrix does not match rollouts")
    variants = x.unsqueeze(1).repeat(1, 4, 1)
    variants.diagonal(dim1=1, dim2=2).copy_(p)
    after = advantages(variants.reshape(-1, 4)).view_as(variants)
    return full, after.diagonal(dim1=1, dim2=2)


def add_diagnostics(groups, mode):
    """Keep the predeclared reward comparison and separately report the advantage check."""
    if any(len(g)!=4 for g in groups):
        raise ValueError("Incomplete GRPO group")
    full, short = counterfactual(
        [[r[mode] for r in g] for g in groups],
        [[r[mode+"_six"] if r["guarded_eligible"] else r[mode] for r in g] for g in groups])
    gaps, per_prompt, warnings, all_warnings = [], [], [], []
    flags = {"no_punctuation":[], "over_six":[], "failed_guard":[]}
    by_group=[]
    for i,g in enumerate(groups):
        within = []
        warning_weight = []
        for j,r in enumerate(g):
            a = full[i,j].item()
            r[mode+"_adv"] = a
            r[mode+"_adv_gain"] = None
            if r["warning"]:
                warnings.append(a)
            for k,flag in zip(flags,(not r["punct"],r["sentences"]>6,r["bad"]),strict=True):
                if flag:
                    flags[k].append(a)
            warning_weight.append(a*r["warning"])
            if r["guarded_eligible"]:
                gain = a - short[i,j].item()
                r[mode+"_adv_gain"] = gain
                within.append(gain)
                gaps.append(gain)
        all_warnings.append(mean(warning_weight))
        if within:
            per_prompt.append(mean(within))
        by_group.append(dict(group=g[0]["group"],eligible=len(within),
                             mean_adv_gain=mean(within) if within else None))
    return dict(eligible=len(gaps),prompts=len(per_prompt),
                by_group=by_group,warning_count=len(warnings),
                flags={k:dict(n=len(v),mean_adv=mean(v) if v else None) for k,v in flags.items()},
                mean_adv_gain=mean(gaps) if gaps else None,
                mean_prompt_adv_gain=mean(per_prompt) if per_prompt else None,
                positive_adv_gain=sum(x>1e-6 for x in gaps),
                warning_adv=mean(warnings) if warnings else None,
                mean_adv_times_warning=mean(all_warnings))
