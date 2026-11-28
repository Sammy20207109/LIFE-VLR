from contextlib import contextmanager
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers.modeling_outputs import CausalLMOutputWithPast
from .native_backend import encode_vision, embeddings, positions, decode, raw_hidden, capture_layer, PrefillObserver
from .geometry import IGNORE_INDEX, pack_ids, cached_no_grad, collapse_teacher, reader_prefix, bbox_indices, visual_basis, feedback, offspace_energy
from .loss import answer_ce
from .timing import measured

def record_layer(model, number, count=1):
    model._life_vlr_last_layer = number
    if model.training and model.config.life_vlr_variant in ('h1', 'life_vlr'):
        model._life_vlr_pending_histogram[number - 1] += count

@torch.no_grad()
def rollout(model, prefixes, vision, references=None):
    (cfg, language) = (model.config, model.model.language_model)
    (ids, mask, _) = pack_ids(prefixes, cfg.pad_token_id, left=True)
    emb = embeddings(model, ids, vision).detach()
    pos = positions(model, ids, emb, mask, vision)
    fixed_layer = getattr(cfg, 'life_vlr_formation_layer', None) if cfg.life_vlr_variant == 'life_vlr' else None
    dynamic = cfg.life_vlr_variant == 'life_vlr' and fixed_layer is None and (references is not None)
    raw_source = cfg.life_vlr_variant in ('h1', 'life_vlr')
    selected = fixed_layer if fixed_layer is not None else cfg.life_vlr_inference_layer if raw_source else cfg.text_config.num_hidden_layers
    candidates = cfg.life_vlr_candidate_layers if dynamic else [selected]
    if any((n not in range(1, cfg.text_config.num_hidden_layers + 1) for n in candidates)):
        raise ValueError('Inference needs a saved formation layer; finish H1/Enhanced training first')
    grounded = cfg.life_vlr_variant in ('h3', 'life_vlr')
    cache = None
    with cached_no_grad(language):
        with PrefillObserver(model, candidates, grounded) as observer:
            out = decode(model, ids, emb, mask, vision, pos=pos, use_cache=True)
        cache = out.past_key_values
        if cache is None or cache.get_seq_length() != ids.shape[1]:
            raise RuntimeError('Native prefill did not create a complete fresh cache')
        if dynamic:
            scores = torch.stack([F.cosine_similarity(observer.states[n].float(), references.float(), dim=-1).mean() for n in candidates])
            if not bool(torch.isfinite(scores).all()):
                raise ValueError('Nonfinite cosine formation selection')
            selected = candidates[int(scores.argmax())]
        (bases, masses, observer_layer) = ([], [], None)
        if grounded:
            (probs, observer_layer) = observer.probabilities(selected, cache, mask)
            image = ids.eq(cfg.image_token_id) & mask.bool()
            for row in range(len(ids)):
                (features, weights) = (emb[row, image[row]], probs[row, image[row]])
                index = weights.argsort(descending=True, stable=True)[:cfg.life_vlr_top_tokens]
                bases.append(visual_basis(features[index], cfg.life_vlr_rank, weights[index]))
                masses.append(weights.sum())
        state = observer.states[selected] if raw_source else out.last_hidden_state[:, -1].detach()
        saved = [feedback(state, bases, cfg.life_vlr_beta) if grounded else state.detach().clone()]
        next_pos = pos[:, :, -1:] + 1
        del out, observer
        for _ in range(1, cfg.life_vlr_latent_steps):
            mask = F.pad(mask, (0, 1), value=1)
            step_ids = ids.new_full((len(ids), 1), cfg.lvr_id)
            with capture_layer(language, selected, last_only=True) as captured:
                out = decode(model, step_ids, saved[-1][:, None], mask, pos=next_pos, cache=cache, use_cache=True)
            cache = out.past_key_values
            state = captured['hidden'] if raw_source else out.last_hidden_state[:, -1].detach()
            saved.append(feedback(state, bases, cfg.life_vlr_beta) if grounded else state.detach().clone())
            next_pos = next_pos + 1
            del out
    del cache
    states = torch.stack(saved, dim=1).detach()
    if not bool(torch.isfinite(states).all()):
        raise ValueError('Nonfinite online latent')
    model._life_vlr_observer_layer = observer_layer
    return (states, bases, selected)

def reader_batch(model, prefixes, suffixes, targets, states, vision, context, formation=False):
    cfg = model.config
    (rows, labels, slots) = ([], [], [])
    count = cfg.life_vlr_latent_steps - 1 if formation else cfg.life_vlr_latent_steps
    for (i, original) in enumerate(prefixes):
        prefix = original if formation else reader_prefix(cfg, original, context)
        tail = original.new_empty(0) if formation else suffixes[i]
        rows.append(torch.cat([prefix, original.new_full((count,), cfg.lvr_id), tail]))
        slots.append(list(range(len(prefix), len(prefix) + count)))
        if not formation:
            target = targets[i].clone()
            for control in (cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_latent_end_id, cfg.lvr_end_id):
                target[tail.eq(control)] = IGNORE_INDEX
            labels.append(torch.cat([target.new_full((len(prefix) + count,), IGNORE_INDEX), target]))
    ids = pad_sequence(rows, batch_first=True, padding_value=cfg.pad_token_id)
    lengths = ids.new_tensor([len(r) for r in rows])
    mask = (torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]).long()
    bank = vision if formation or context != 'question_latent' else None
    emb = embeddings(model, ids, bank)
    for (i, slot) in enumerate(slots):
        emb[i, slot] = states[i, :count].to(emb.dtype)
    labels = None if formation else pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
    return (ids, emb, mask, labels, bank)

def online_training(model, input_ids, labels, mask, vision, groups, context):
    (cfg, language) = (model.config, model.model.language_model)
    (ids, target, mask, starts, ends) = collapse_teacher(cfg, input_ids, labels, mask)
    prefixes = [ids[i, :int(start) + 1] for (i, start) in enumerate(starts)]
    suffixes = [ids[i, int(end):int(mask[i].sum())] for (i, end) in enumerate(ends)]
    suffix_targets = [target[i, int(end):int(mask[i].sum())] for (i, end) in enumerate(ends)]
    grounded = cfg.life_vlr_variant in ('h3', 'life_vlr')
    (bbox_bases, references, counts) = ([], [], [])
    if grounded:
        if groups is None or len(groups) != len(ids):
            raise ValueError('Grounding requires sample-preserving ROI groups')
        offset = 0
        for (row, regions) in zip(ids, groups):
            count = int(row.eq(cfg.image_token_id).sum())
            features = vision.features[offset:offset + count]
            offset += count
            indices = bbox_indices(regions, count, cfg.life_vlr_bbox_max_tokens)
            bbox_bases.append(visual_basis(features[indices], cfg.life_vlr_rank))
            references.append(features[indices].float().mean(0))
            counts.append(len(indices))
    with measured(model, 'rollout'):
        (states, attention_bases, layer) = rollout(model, prefixes, vision, torch.stack(references) if cfg.life_vlr_variant == 'life_vlr' else None)
    record_layer(model, layer, len(ids) * cfg.life_vlr_latent_steps)
    batch = reader_batch(model, prefixes, suffixes, suffix_targets, states, vision, context)
    (rid, remb, rmask, rlabels, rbank) = batch
    prediction_positions = starts[:, None] + torch.arange(cfg.life_vlr_latent_steps, device=ids.device)[None]
    rows = torch.arange(len(ids), device=ids.device)[:, None]
    predicted = None
    if grounded and context != 'full':
        (fid, femb, fmask, _, fbank) = reader_batch(model, prefixes, suffixes, suffix_targets, states, vision, 'full', formation=True)
        with measured(model, 'formation'), capture_layer(language, layer) as captured:
            output = decode(model, fid, femb, fmask, fbank, use_cache=False)
        source = captured.pop('hidden') if cfg.life_vlr_variant == 'life_vlr' else output.last_hidden_state
        predicted = source[rows, prediction_positions]
        del output, femb, source
    with measured(model, 'reader'), capture_layer(language, layer) as captured:
        output = decode(model, rid, remb, rmask, rbank, use_cache=False)
    if grounded and context == 'full':
        source = captured.pop('hidden') if cfg.life_vlr_variant == 'life_vlr' else output.last_hidden_state
        predicted = source[rows, prediction_positions]
    with measured(model, 'ce'):
        ce = answer_ce(model, output.last_hidden_state, rlabels)
    ground = ce.new_zeros(())
    if grounded:
        energy = torch.stack([offspace_energy(value, basis) for (value, basis) in zip(predicted, bbox_bases)])
        ground = energy.mean()
        if model.training and (not predicted.requires_grad):
            raise RuntimeError('Grounding must supervise differentiable full-context formation predictions')
    model._life_vlr_metrics = {'ce': float(ce.detach()), 'ground': float(ground.detach()), 'context': context, 'formation_layer': layer, 'attention_observer': model._life_vlr_observer_layer, 'reader_image_tokens': int(rid.eq(cfg.image_token_id).sum()), 'batch_rows': len(rid), 'reader_tokens': rid.numel(), 'reader_padding_fraction': 1 - float(rmask.sum()) / rmask.numel(), 'formation_gradient_passes': 2 if grounded and context != 'full' else 1}
    return CausalLMOutputWithPast(loss=ce + cfg.life_vlr_ground_weight * ground)

@contextmanager
def teacher_selector(model, rows, prediction_positions, reference):
    (selected, handles) = ({}, [])
    for number in model.config.life_vlr_candidate_layers:

        def hook(module, args, output, number=number):
            hidden = raw_hidden(output)
            with torch.no_grad():
                score = F.cosine_similarity(hidden[rows, prediction_positions].float(), reference.float(), dim=-1).mean()
                if not selected or bool(score > selected['score']):
                    selected.update(score=score.detach(), hidden=hidden, layer=number)
        handles.append(model.model.language_model.layers[number - 1].register_forward_hook(hook))
    try:
        yield selected
    finally:
        for handle in handles:
            handle.remove()

def teacher_training(model, ids, labels, mask, vision, groups):
    cfg = model.config
    if groups is None or len(groups) != len(ids):
        raise ValueError('Teacher SFT requires one ordered ROI-token list per example')
    emb = embeddings(model, ids, vision)
    (rows, slots, references, offset) = ([], [], [], 0)
    for (i, regions) in enumerate(groups):
        count = int(ids[i].eq(cfg.image_token_id).sum())
        features = vision.features[offset:offset + count]
        offset += count
        indices = torch.cat([r.flatten().long() for r in regions])
        slot = torch.nonzero(ids[i].eq(cfg.lvr_id)).flatten()
        if len(slot) != len(indices) or not len(slot) or bool(indices.lt(0).any()) or bool(indices.ge(count).any()):
            raise ValueError('ROI teacher placeholders and original ordered bbox token targets disagree')
        target = features[indices].detach()
        emb[i, slot] = target.to(emb.dtype)
        rows.append(slot.new_full(slot.shape, i))
        slots.append(slot)
        references.append(target)
    (rows, slots, reference) = (torch.cat(rows), torch.cat(slots), torch.cat(references))
    if bool(slots.eq(0).any()):
        raise ValueError('A teacher latent needs a preceding prediction position')
    if cfg.life_vlr_variant == 'h1':
        with teacher_selector(model, rows, slots - 1, reference) as selected:
            output = decode(model, ids, emb, mask, vision, use_cache=False)
        predicted = selected['hidden'][rows, slots - 1]
        layer = selected['layer']
    else:
        output = decode(model, ids, emb, mask, vision, use_cache=False)
        predicted = output.last_hidden_state[rows, slots - 1]
        layer = cfg.text_config.num_hidden_layers
    record_layer(model, layer, len(slots))
    ce = answer_ce(model, output.last_hidden_state, labels, ignore_latent=True)
    mse = F.mse_loss(predicted.float(), reference.float())
    model._life_vlr_metrics = {'ce': float(ce.detach()), 'mse': float(mse.detach()), 'formation_layer': layer}
    return CausalLMOutputWithPast(loss=ce + cfg.life_vlr_point_mse_weight * mse)

def training_forward(model, ids, labels, mask, pixels, grid, groups, context):
    if pixels is None or grid is None or len(grid) != len(ids):
        raise ValueError('Formation always requires one full original image per sample')
    if mask is None:
        mask = torch.ones_like(ids)
    with measured(model, 'vision'):
        vision = encode_vision(model, pixels, grid)
    if model.config.life_vlr_variant in ('origin', 'h1'):
        return teacher_training(model, ids, labels, mask, vision, groups)
    return online_training(model, ids, labels, mask, vision, groups, context)

@torch.no_grad()
def generate(model, input_ids, **kwargs):
    cfg = model.config
    if input_ids is None or len(input_ids) != 1 or model.training:
        raise ValueError('Call eval() and use one original image/question per inference')
    requested = kwargs.pop('lvr_steps', [cfg.life_vlr_latent_steps])
    if list(requested) != [cfg.life_vlr_latent_steps] or kwargs.pop('decoding_strategy', 'steps') != 'steps':
        raise ValueError("Use the checkpoint's fixed latent count")
    budget = kwargs.pop('max_new_tokens', 512)
    if type(budget) is not int or budget <= cfg.life_vlr_latent_steps + 2:
        raise ValueError('Token budget must leave room for an answer after latent controls')
    if kwargs.pop('do_sample', False) or kwargs.pop('num_beams', 1) != 1 or kwargs.pop('num_return_sequences', 1) != 1 or kwargs.pop('return_dict_in_generate', False):
        raise ValueError('This benchmark entry supports greedy, single-sequence generation')
    mask = kwargs.pop('attention_mask', torch.ones_like(input_ids))
    (pixels, grid) = (kwargs.pop('pixel_values', None), kwargs.pop('image_grid_thw', None))
    for ignored in ('mm_token_type_ids', 'use_cache', 'pad_token_id'):
        kwargs.pop(ignored, None)
    eos = kwargs.pop('eos_token_id', model.generation_config.eos_token_id)
    if kwargs or pixels is None or grid is None or (len(grid) < 1):
        raise ValueError(f'Unsupported inference arguments or missing images: {sorted(kwargs)}')
    prompt = input_ids[0, mask[0].bool()]
    if bool(torch.isin(prompt, prompt.new_tensor([cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_end_id])).any()):
        raise ValueError('Pass the native chat generation prompt without latent controls')
    prefix = torch.cat([prompt, prompt.new_tensor([cfg.lvr_start_id])])
    vision = encode_vision(model, pixels, grid)
    (states, _, layer) = rollout(model, [prefix], vision)
    record_layer(model, layer)
    suffix = prompt.new_tensor([cfg.lvr_end_id])
    (rid, emb, mask, _, bank) = reader_batch(model, [prefix], [suffix], [suffix.new_full(suffix.shape, IGNORE_INDEX)], states, vision, 'full')
    pos = positions(model, rid, emb, mask, bank)
    output = decode(model, rid, emb, mask, bank, pos=pos, use_cache=True)
    (next_pos, cache) = (pos[:, :, -1:] + 1, output.past_key_values)
    banned = [cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_latent_end_id, cfg.lvr_end_id, cfg.image_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id]
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    generated = []
    for _ in range(budget - cfg.life_vlr_latent_steps - 2):
        logits = model.lm_head(output.last_hidden_state[:, -1]).float()
        logits[:, banned] = -float('inf')
        token = logits.argmax(-1)
        generated.append(token)
        if int(token[0]) in eos:
            break
        mask = F.pad(mask, (0, 1), value=1)
        output = decode(model, token[:, None], model.get_input_embeddings()(token[:, None]), mask, pos=next_pos, cache=cache, use_cache=True)
        (cache, next_pos) = (output.past_key_values, next_pos + 1)
    controls = input_ids.new_tensor([[cfg.lvr_start_id] + [cfg.lvr_id] * cfg.life_vlr_latent_steps + [cfg.lvr_end_id]])
    return torch.cat([input_ids, controls, torch.stack(generated, dim=1)], dim=1)
