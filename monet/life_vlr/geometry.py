import torch
import torch.nn.functional as F

@torch.no_grad()
def visual_basis(features, rank=16, weights=None):
    if int(rank) < 1:
        raise ValueError('Visual rank must be positive')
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

def project(vector, basis):
    values = vector.float()
    basis = basis.detach().to(device=values.device, dtype=values.dtype)
    return values @ basis @ basis.transpose(0, 1)

def norm_preserving_feedback(raw, basis, beta=0.2):
    with torch.autocast(device_type=raw.device.type, enabled=False):
        values = raw.float()
        blended = (1.0 - beta) * values + beta * project(values, basis)
        norm = values.norm(dim=-1, keepdim=True)
        blended = blended * (norm / blended.norm(dim=-1, keepdim=True).clamp_min(1e-08))
        return blended.to(raw.dtype)

def region_ground_loss(raw, basis):
    with torch.autocast(device_type=raw.device.type, enabled=False):
        values = raw.float()
        residual = values - project(values, basis)
        return residual.square().sum(dim=-1) / values.square().sum(dim=-1).clamp_min(1e-08)

@torch.no_grad()
def choose_formation_layer(raw_layers, region_features):
    if len(raw_layers) < 2:
        raise ValueError('Formation-layer selection requires at least two decoder layers')
    candidates = torch.stack([state.detach().float() for state in raw_layers[:-1]])
    target = region_features.detach().float().mean(0).to(candidates.device)
    scores = F.cosine_similarity(candidates, target.unsqueeze(0), dim=-1)
    return int(scores.argmax()) + 1
