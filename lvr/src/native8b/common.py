from contextlib import contextmanager
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from .profiles import curriculum
IGNORE_INDEX = -100
GENERIC_QUESTION = 'Answer the original question using the latent information.'
CONTEXTS = ('full', 'question_latent', 'image_latent')
VARIANTS = ('origin', 'life_vlr')
RECIPE = 'qwen3_native_life_vlr_v1'

def context_for_step(variant, step, schedule=None):
    schedule = curriculum(variant) if schedule is None else schedule
    total = sum(schedule.values())
    if type(step) is not int or not 0 <= step < total:
        raise ValueError(f'{variant} requires step in 0..{total - 1}')
    boundary = 0
    for context in CONTEXTS:
        boundary += schedule.get(context, 0)
        if step < boundary:
            return context

def pack(rows, embeddings, pad_id, left=False):
    ids = pad_sequence([r.flip(0) if left else r for r in rows], batch_first=True, padding_value=pad_id)
    emb = pad_sequence([e.flip(0) if left else e for e in embeddings], batch_first=True)
    if left:
        (ids, emb) = (ids.flip(1), emb.flip(1))
    lengths = ids.new_tensor([len(r) for r in rows])
    positions = torch.arange(ids.shape[1], device=ids.device)[None]
    mask = positions >= ids.shape[1] - lengths[:, None] if left else positions < lengths[:, None]
    return (ids, emb, mask.long(), lengths)

@contextmanager
def cached_no_grad(language):
    flags = [(m, m.gradient_checkpointing) for m in language.modules() if hasattr(m, 'gradient_checkpointing')]
    try:
        for (module, _) in flags:
            module.gradient_checkpointing = False
        with torch.no_grad():
            yield
    finally:
        for (module, flag) in flags:
            module.gradient_checkpointing = flag

def collapse_teacher(config, ids, labels, mask):
    (rows, targets, starts) = ([], [], [])
    if mask is None:
        mask = torch.ones_like(ids)
    for (row, target, valid) in zip(ids, labels, mask):
        (row, target) = (row[valid.bool()], target[valid.bool()])
        left = torch.nonzero(row.eq(config.lvr_start_id)).flatten().tolist()
        right = torch.nonzero(row.eq(config.lvr_end_id)).flatten().tolist()
        if not left or len(left) != len(right) or any((a >= b for (a, b) in zip(left, right))) or any((right[i] >= left[i + 1] for i in range(len(left) - 1))):
            raise ValueError('Malformed one/multi-ROI teacher section')
        if bool(target[:left[0]].ne(IGNORE_INDEX).any()):
            raise ValueError('Formation prefix contains teacher answer text')
        if bool(row[right[-1] + 1:].eq(config.life_vlr_im_start_id).any()):
            raise ValueError('Only one original image/question/answer per sample is supported')
        rows.append(torch.cat([row[:left[0] + 1], row[right[-1]:]]))
        targets.append(torch.cat([target[:left[0] + 1], target[right[-1]:]]))
        starts.append(left[0])
    ids = pad_sequence(rows, batch_first=True, padding_value=config.pad_token_id)
    labels = pad_sequence(targets, batch_first=True, padding_value=IGNORE_INDEX)
    lengths = ids.new_tensor([len(r) for r in rows])
    mask = (torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]).long()
    starts = ids.new_tensor(starts)
    return (ids, labels, mask, starts, starts + 1)

def configure_generic(config, processor):
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': GENERIC_QUESTION}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    marker = '<|vision_start|><|image_pad|><|vision_end|>'
    if text.count(marker) != 1:
        raise ValueError('Native generic prompt must contain one image placeholder')
    (before, after) = text.split(marker)
    config.life_vlr_generic_question = GENERIC_QUESTION
    config.life_vlr_generic_prompt = text
    config.life_vlr_generic_prefix_ids = processor.tokenizer.encode(before, add_special_tokens=False)
    config.life_vlr_generic_suffix_ids = processor.tokenizer.encode(after, add_special_tokens=False)

def reader_prefix(config, original, context):
    if context not in CONTEXTS or int(original[-1]) != config.lvr_start_id:
        raise ValueError('Reader prefix must end at lvr_start')
    if context == 'full':
        return original.clone()
    starts = torch.nonzero(original.eq(config.vision_start_token_id)).flatten()
    ends = torch.nonzero(original.eq(config.vision_end_token_id)).flatten()
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError('Expected one still-image span')
    (start, end) = (int(starts[0]), int(ends[0]))
    if end <= start + 1 or not bool(original[start + 1:end].eq(config.image_token_id).all()):
        raise ValueError('Malformed native image span')
    if context == 'question_latent':
        return torch.cat([original[:start], original[end + 1:]])
    return torch.cat([original.new_tensor(config.life_vlr_generic_prefix_ids), original[start:end + 1], original.new_tensor(config.life_vlr_generic_suffix_ids), original.new_tensor([config.lvr_start_id])])

@torch.no_grad()
def bbox_indices(regions, token_count, limit):
    groups = [torch.unique(r.flatten().long(), sorted=True) for r in regions if r.numel()]
    if not groups:
        raise ValueError('Empty bbox visual-token targets')
    union = torch.unique(torch.cat(groups), sorted=True)
    if bool(union.lt(0).any()) or bool(union.ge(token_count).any()):
        raise ValueError("ROI token index is outside its sample's image")
    if not limit or len(union) <= limit:
        return union
    if len(groups) > limit:
        raise ValueError('bbox_max_tokens must retain at least one token per region')
    quota = max(1, limit // len(groups))
    selected = torch.unique(torch.cat([g[torch.linspace(0, len(g) - 1, min(len(g), quota), device=g.device).round().long()] for g in groups]), sorted=True)
    remaining = union[~torch.isin(union, selected)]
    count = min(limit - len(selected), len(remaining))
    if count:
        selected = torch.cat([selected, remaining[torch.linspace(0, len(remaining) - 1, count, device=remaining.device).round().long()]]).sort().values
    return selected

@torch.no_grad()
def visual_basis(features, rank, weights=None):
    with torch.autocast(device_type=features.device.type, enabled=False):
        x = features.detach().float()
        valid = x.norm(dim=-1).gt(1e-08)
        x = F.normalize(x[valid], dim=-1)
        if not len(x) or not bool(torch.isfinite(x).all()):
            raise ValueError('Empty/nonfinite visual basis features')
        w = x.new_ones(len(x)) if weights is None else weights.detach().float()[valid]
        if not bool(torch.isfinite(w).all()) or bool(w.lt(0).any()) or (not bool(w.sum().gt(0))):
            raise ValueError('Invalid visual attention weights')
        w = w / w.sum()
        mean = (w[:, None] * x).sum(0)
        (columns, residual) = ([], x - mean)
        if bool(mean.norm().gt(1e-08)):
            unit = F.normalize(mean, dim=0)
            columns.append(unit[:, None])
            residual = residual - (residual @ unit)[:, None] * unit
        count = min(rank - len(columns), len(x), x.shape[1] - len(columns))
        if count > 0:
            (_, singular, vh) = torch.linalg.svd(residual * w.sqrt()[:, None], full_matrices=False)
            tolerance = torch.maximum(singular[0] * 1e-05, singular.new_tensor(1e-07))
            count = min(count, int(singular.gt(tolerance).sum()))
            if count:
                columns.append(vh[:count].T)
        if not columns:
            raise ValueError('Zero-rank visual subspace')
        return torch.linalg.qr(torch.cat(columns, dim=1), mode='reduced')[0].detach()

def project(value, basis):
    return value @ basis @ basis.T

def offspace_energy(states, basis):
    with torch.autocast(device_type=states.device.type, enabled=False):
        value = states.float()
        return (value - project(value, basis.float())).square().sum(-1) / value.square().sum(-1).clamp_min(1e-08)

@torch.no_grad()
def feedback(states, bases, beta):
    if beta == 0:
        return states.detach().clone()
    with torch.autocast(device_type=states.device.type, enabled=False):
        values = []
        for (value, basis) in zip(states.float(), bases):
            mixed = (1 - beta) * value + beta * project(value, basis)
            if bool(mixed.norm().gt(1e-08)):
                mixed = mixed * (value.norm() / mixed.norm())
            elif bool(value.norm().gt(1e-08)):
                raise ValueError('Projection removed the complete nonzero latent')
            values.append(mixed)
        return torch.stack(values).to(states.dtype).detach()

def answer_ce(model, hidden, labels, ignore_latent=False):
    valid = labels[:, 1:].ne(IGNORE_INDEX)
    if ignore_latent:
        valid &= labels[:, 1:].ne(model.config.lvr_id)
    targets = labels[:, 1:][valid]
    hidden = hidden[:, :-1][valid]
    if not len(targets):
        raise ValueError('No supervised answer/text positions')

    def chunk_loss(value, target):
        return F.cross_entropy(model.lm_head(value).float(), target, reduction='sum')
    total = hidden.new_zeros((), dtype=torch.float32)
    with set_checkpoint_early_stop(False):
        for begin in range(0, len(targets), 128):
            args = (hidden[begin:begin + 128], targets[begin:begin + 128])
            total = total + (checkpoint(chunk_loss, *args, use_reentrant=False) if model.training and model.is_gradient_checkpointing else chunk_loss(*args))
    return total / len(targets)
