"""Project the optimizer's actual adapter step against a format loss gradient."""

import torch


@torch.no_grad()
def project_step(parameters, previous, format_gradients):
    """Enforce a nonpositive first-order format-loss change in LoRA coordinates."""
    terms = [(p, old, g) for p, old, g in zip(parameters, previous, format_gradients, strict=True)
             if g is not None]
    if not terms:
        raise ValueError("The format loss is disconnected from all adapter parameters")
    if any(p.dtype != torch.float32 or p.device != terms[0][0].device for p, _, _ in terms):
        raise ValueError("Projection requires float32 adapters on one device")
    dot = torch.stack([torch.dot((p - old).flatten(), g.flatten()) for p, old, g in terms]).double().sum()
    norm2 = torch.stack([torch.dot(g.flatten(), g.flatten()) for _, _, g in terms]).double().sum()
    directional, squared = map(float, (dot, norm2))
    if not torch.isfinite(torch.stack((dot, norm2))).all():
        raise FloatingPointError("Nonfinite format projection")
    if directional <= 0:
        return dict(proposed_change=directional, projected_change=directional, correction=0.0)
    correction = directional / squared
    for parameter, _, gradient in terms:
        parameter.add_(gradient, alpha=-correction)
    after = float(torch.stack([torch.dot((p - old).flatten(), g.flatten())
                               for p, old, g in terms]).double().sum())
    if not torch.isfinite(torch.tensor(after)) or after > max(5e-7 * directional, 1e-7):
        raise FloatingPointError(f"Projected format derivative remains positive: {after}")
    return dict(proposed_change=directional, projected_change=after, correction=correction)
