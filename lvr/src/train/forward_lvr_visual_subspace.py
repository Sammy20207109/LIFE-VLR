from dataclasses import dataclass
import torch
import torch.nn.functional as F
from transformers.utils import ModelOutput

@torch.no_grad()
def visual_basis(features, rank, weights=None):
    with torch.autocast(device_type=features.device.type, enabled=False):
        features = features.detach().float()
        if features.ndim != 2 or not len(features) or (not bool(torch.isfinite(features).all())):
            raise ValueError('Expected finite nonempty pre-decoder visual features')
        nonzero = features.norm(dim=-1).gt(1e-08)
        features = features[nonzero]
        if not len(features):
            raise ValueError('Cannot ground latents in zero visual features')
        directions = F.normalize(features, dim=-1)
        weights = directions.new_ones(len(directions)) if weights is None else weights.detach().float()[nonzero]
        if not bool(torch.isfinite(weights).all()) or bool(weights.lt(0).any()) or (not bool(weights.sum().gt(0))):
            raise ValueError('PCA weights must be finite, nonnegative and nonzero')
        weights = weights / weights.sum()
        mean = (weights[:, None] * directions).sum(0)
        columns = []
        residual = directions - mean
        if bool(mean.norm().gt(1e-08)):
            unit = F.normalize(mean, dim=0)
            columns.append(unit[:, None])
            residual = residual - (residual @ unit)[:, None] * unit
        remaining = min(rank - len(columns), len(directions), directions.shape[1] - len(columns))
        if remaining > 0:
            (_, singular, vh) = torch.linalg.svd(residual * weights.sqrt()[:, None], full_matrices=False)
            tolerance = torch.maximum(singular[0] * 1e-05, singular.new_tensor(1e-07))
            count = min(remaining, int(singular.gt(tolerance).sum()))
            if count:
                columns.append(vh[:count].T)
        if not columns:
            raise ValueError('Visual subspace has zero numerical rank')
        (basis, _) = torch.linalg.qr(torch.cat(columns, dim=1), mode='reduced')
        return basis.detach()

def project(state, basis):
    return state @ basis @ basis.T

def offspace_energy(states, basis):
    with torch.autocast(device_type=states.device.type, enabled=False):
        value = states.float()
        return (value - project(value, basis.float())).square().sum(-1) / value.square().sum(-1).clamp_min(1e-08)

@torch.no_grad()
def projected_feedback(states, bases, beta):
    if beta == 0:
        return states.detach().clone()
    with torch.autocast(device_type=states.device.type, enabled=False):
        values = []
        for (state, basis) in zip(states.float(), bases):
            mixed = (1 - beta) * state + beta * project(state, basis)
            norm = mixed.norm()
            if bool(norm.gt(1e-08)):
                mixed = mixed * (state.norm() / norm)
            elif bool(state.norm().gt(1e-08)):
                raise ValueError('Soft projection removed the entire nonzero latent')
            values.append(mixed)
        return torch.stack(values).to(states.dtype).detach()

@torch.no_grad()
def bbox_indices(regions, token_count, limit):
    groups = [torch.unique(region.flatten().long(), sorted=True) for region in regions if region.numel()]
    if not groups:
        raise ValueError('An example has no nonempty bbox visual-token set')
    indices = torch.unique(torch.cat(groups), sorted=True)
    if bool(indices.lt(0).any()) or bool(indices.ge(token_count).any()):
        raise ValueError("BBox indices do not belong to this example's image")
    if not limit or len(indices) <= limit:
        return indices
    if len(groups) > limit:
        raise ValueError('bbox_max_tokens must allow at least one token per bbox')
    quota = max(1, limit // len(groups))
    chosen = []
    for group in groups:
        slots = torch.linspace(0, len(group) - 1, min(len(group), quota), device=group.device).round().long()
        chosen.append(group[slots])
    selected = torch.unique(torch.cat(chosen), sorted=True)
    remaining = indices[~torch.isin(indices, selected)]
    count = min(limit - len(selected), len(remaining))
    if count:
        slots = torch.linspace(0, len(remaining) - 1, count, device=remaining.device).round().long()
        selected = torch.cat([selected, remaining[slots]]).sort().values
    return selected

@dataclass
class ManifoldOutput(ModelOutput):
    loss: torch.Tensor = None
    loss_ce: torch.Tensor = None
    loss_lvr: torch.Tensor = None
    attention_offspace: torch.Tensor = None
    latent_norm: torch.Tensor = None
    adjacent_cosine: torch.Tensor = None
    image_attention_mass: torch.Tensor = None
    bbox_rank: torch.Tensor = None
    attention_rank: torch.Tensor = None
    logits: torch.Tensor = None
