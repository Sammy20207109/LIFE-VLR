from contextlib import contextmanager
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import rotate_half
from src.constants import IGNORE_INDEX
from src.train.forward_lvr_rollout_helpers import pack
from src.train.forward_lvr_cached_rollout import cached_no_grad_context, rope_components
from src.train.forward_lvr_reader_context import GENERIC_QUESTION, CONTEXTS, configure_prompt, reader_prefix, collapse_teacher_blocks, reader_embeddings, answer_ce
from src.train.forward_lvr_visual_subspace import visual_basis, bbox_indices, projected_feedback, offspace_energy, ManifoldOutput
from src.train.monkey_patch_forward_lvr_embedding_helpers import _prepare_base_embeddings, _full_position_ids
RECIPE = 'csim_formation_modal_inference_context_curriculum_bbox_grounding_v1'
SETTING_NAMES = ('latent_steps', 'rank', 'top_tokens', 'bbox_max_tokens', 'ground_weight', 'beta')

def context_for_step(completed_updates):
    if type(completed_updates) is not int or not 0 <= completed_updates < 5000:
        raise ValueError('The LVR + LIFE-VLR schedule contains exactly 5000 optimizer updates')
    if completed_updates < 1000:
        return 'full'
    return 'question_latent' if completed_updates < 3000 else 'image_latent'

def configure_generic(config, processor):
    temporary = SimpleNamespace()
    configure_prompt(temporary, processor)
    for suffix in ('question', 'prefix_ids', 'suffix_ids', 'prompt'):
        setattr(config, 'life_vlr_generic_' + suffix, getattr(temporary, 'reader_context_generic_' + suffix))

def prompt_config(config):
    return SimpleNamespace(pad_token_id=config.pad_token_id, lvr_start_id=config.lvr_start_id, lvr_end_id=config.lvr_end_id, vision_start_token_id=config.vision_start_token_id, vision_end_token_id=config.vision_end_token_id, image_token_id=config.image_token_id, reader_context_im_start_id=config.life_vlr_im_start_id, reader_context_generic_prefix_ids=config.life_vlr_generic_prefix_ids, reader_context_generic_suffix_ids=config.life_vlr_generic_suffix_ids)

def block_hidden(output):
    return output[0] if isinstance(output, (tuple, list)) else output

class FormationObserver:

    def __init__(self, language, layers):
        (self.language, self.layers) = (language, layers)
        (self.states, self.queries, self.handles) = ({}, {}, [])

    def __enter__(self):
        for number in self.layers:
            block = self.language.layers[number - 1]
            if getattr(block.self_attn, 'sliding_window', None) is not None:
                raise ValueError('Formation candidates need full attention')
            self.handles.append(block.register_forward_hook(self.capture_state(number)))
            self.handles.append(block.self_attn.register_forward_pre_hook(self.capture_query(number), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def capture_state(self, number):

        @torch.no_grad()
        def hook(module, args, output):
            self.states[number] = block_hidden(output)[:, -1].detach().clone()
        return hook

    def capture_query(self, number):

        @torch.no_grad()
        def hook(attention, args, kwargs):
            hidden = kwargs.get('hidden_states', args[0] if args else None)[:, -1:]
            (cos, sin) = rope_components(attention, kwargs['position_embeddings'])
            query = attention.q_proj(hidden).view(len(hidden), 1, attention.num_heads, attention.head_dim).transpose(1, 2)
            self.queries[number] = (query * cos[:, -1:][:, None] + rotate_half(query) * sin[:, -1:][:, None]).detach()
        return hook

@contextmanager
def capture_layer(language, number, last_only=False):
    captured = {}

    def hook(module, args, output):
        hidden = block_hidden(output)
        captured['hidden'] = hidden[:, -1].detach().clone() if last_only else hidden
    handle = language.layers[number - 1].register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()

@torch.no_grad()
def attention_weights(attention, query, cache, mask):
    keys = cache[attention.layer_idx][0]
    if keys.shape[-2] != mask.shape[1]:
        raise ValueError('Formation-layer KV and prompt mask disagree')
    with torch.autocast(device_type=keys.device.type, enabled=False):
        query = query.float().reshape(len(keys), attention.num_key_value_heads, attention.num_key_value_groups, 1, attention.head_dim)
        scores = torch.einsum('bkgtd,bksd->bkgts', query, keys.float()).reshape(len(keys), attention.num_heads, -1)
        return (scores * attention.scaling).masked_fill(~mask[:, None].bool(), -float('inf')).softmax(-1).mean(1)

@torch.no_grad()
def cache_latents(self, rows, embeddings, grid, visual_reference=None):
    (cfg, language) = (self.config, self.model.language_model)
    (ids, emb, mask, _) = pack(rows, [value.detach() for value in embeddings], cfg.pad_token_id or 0, left=True)
    if not bool(ids[:, -1].eq(cfg.lvr_start_id).all()):
        raise ValueError('Formation prompt must end at lvr_start')
    image = ids.eq(cfg.image_token_id) & mask.bool()
    if not bool(image.any(-1).all()):
        raise ValueError('Formation always uses full original image/question')
    if visual_reference is None:
        selected = cfg.life_vlr_inference_layer
        if selected not in cfg.life_vlr_candidate_layers or not sum(cfg.life_vlr_layer_histogram):
            raise ValueError('Inference requires a saved global formation-layer histogram')
        candidates = [selected]
    else:
        candidates = cfg.life_vlr_candidate_layers
    positions = _full_position_ids(self, ids, mask, grid, None, None, None)
    output = cache = None
    try:
        with cached_no_grad_context(language):
            with FormationObserver(language, candidates) as observation:
                output = language(inputs_embeds=emb, position_ids=positions, attention_mask=mask, past_key_values=None, use_cache=True, output_hidden_states=False, output_attentions=False, return_dict=True)
            cache = output.past_key_values
            if cache is None or cache.get_seq_length() != ids.shape[1]:
                raise RuntimeError('Formation prefill did not produce fresh KV')
            if visual_reference is not None:
                with torch.autocast(device_type=emb.device.type, enabled=False):
                    scores = torch.stack([F.cosine_similarity(observation.states[number].float(), visual_reference.float(), dim=-1).mean() for number in candidates])
                if not bool(torch.isfinite(scores).all()):
                    raise ValueError('Nonfinite formation cosine scores')
                selected = candidates[int(scores.argmax())]
                best_cosine = scores.max().detach()
            else:
                best_cosine = emb.new_zeros((), dtype=torch.float32)
            attention = language.layers[selected - 1].self_attn
            probabilities = attention_weights(attention, observation.queries[selected], cache, mask)
            (bases, masses) = ([], [])
            for row in range(len(rows)):
                (features, weights) = (emb[row, image[row]], probabilities[row, image[row]])
                masses.append(weights.sum())
                indices = weights.argsort(descending=True, stable=True)[:min(cfg.life_vlr_top_tokens, len(weights))]
                bases.append(visual_basis(features[indices], cfg.life_vlr_rank, weights[indices]))
            state = observation.states[selected]
            feedback = projected_feedback(state, bases, cfg.life_vlr_beta)
            (saved, shapes) = ([feedback], [tuple(emb.shape[:2])])
            next_position = positions[:, :, -1:] + 1
            del output, observation, probabilities
            output = None
            with capture_layer(language, selected, last_only=True) as captured:
                for _ in range(1, cfg.life_vlr_latent_steps):
                    mask = F.pad(mask, (0, 1), value=1)
                    output = language(inputs_embeds=feedback[:, None], position_ids=next_position, attention_mask=mask, past_key_values=cache, use_cache=True, cache_position=ids.new_tensor([cache.get_seq_length()]), output_hidden_states=False, output_attentions=False, return_dict=True)
                    cache = output.past_key_values
                    feedback = projected_feedback(captured.pop('hidden'), bases, cfg.life_vlr_beta)
                    saved.append(feedback)
                    shapes.append((len(rows), 1))
                    next_position = next_position + 1
                    del output
                    output = None
        states = torch.stack(saved, dim=1)
        if states.requires_grad or not bool(torch.isfinite(states).all()):
            raise RuntimeError('Expected finite detached formation feedbacks')
        self._last_life_vlr_rollout_shapes = shapes
        return (states, bases, torch.stack(masses).detach(), selected, best_cosine)
    finally:
        del output, cache
        self.model.rope_deltas = None

def reader_batch(self, original_prefixes, suffixes, suffix_labels, states, bank, grid, context):
    cfg = self.config
    prefixes = [reader_prefix(prompt_config(cfg), row, context) for row in original_prefixes]
    (rows, labels, slots) = ([], [], [])
    for (row, prefix) in enumerate(prefixes):
        controls = prefix.new_full((cfg.life_vlr_latent_steps,), cfg.lvr_id)
        slots.append(list(range(len(prefix), len(prefix) + len(controls))))
        rows.append(torch.cat([prefix, controls, suffixes[row]]))
        target = suffix_labels[row].clone()
        for token in (cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_end_id, cfg.lvr_latent_end_id):
            target[suffixes[row].eq(token)] = IGNORE_INDEX
        labels.append(torch.cat([target.new_full((len(prefix) + len(controls),), IGNORE_INDEX), target]))
    ids = pad_sequence(rows, batch_first=True, padding_value=cfg.pad_token_id or 0)
    labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
    lengths = ids.new_tensor([len(row) for row in rows])
    mask = (torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]).long()
    visual = None if context == 'question_latent' else bank
    embeds = reader_embeddings(self, ids, mask, slots, states, visual)
    self.model.rope_deltas = None
    positions = _full_position_ids(self, ids, mask, None if context == 'question_latent' else grid, None, None, None)
    return (ids, labels, mask, embeds, positions)

def training_forward(self, input_ids, labels, mask, pixels, grid, roi_groups, context):
    (cfg, language) = (self.config, self.model.language_model)
    if context not in CONTEXTS or pixels is None or grid is None or (len(grid) != len(input_ids)):
        raise ValueError('LIFE-VLR latent formation requires one complete input image per sample')
    if roi_groups is None or len(roi_groups) != len(input_ids):
        raise ValueError('Use the sample-preserving ROI collator')
    (ids, targets, mask, starts, ends) = collapse_teacher_blocks(prompt_config(cfg), input_ids, labels, mask)
    with torch.no_grad():
        base = _prepare_base_embeddings(self, ids, None, pixels, None, grid, None).detach()
    image = ids.eq(cfg.image_token_id) & mask.bool()
    (bank, bbox_bases, references, selected_counts) = (base[image].detach(), [], [], [])
    for (row, groups) in enumerate(roi_groups):
        features = base[row, image[row]]
        indices = bbox_indices(groups, len(features), cfg.life_vlr_bbox_max_tokens)
        selected_counts.append(len(indices))
        bbox_bases.append(visual_basis(features[indices], cfg.life_vlr_rank))
        references.append(features[indices].float().mean(0))
    prefixes = [ids[row, :int(start) + 1] for (row, start) in enumerate(starts)]
    prefix_embeds = [base[row, :int(start) + 1] for (row, start) in enumerate(starts)]
    (saved, attention_bases, masses, layer, cosine) = cache_latents(self, prefixes, prefix_embeds, grid, torch.stack(references))
    suffixes = [ids[row, int(end):int(mask[row].sum())] for (row, end) in enumerate(ends)]
    suffix_labels = [targets[row, int(end):int(mask[row].sum())] for (row, end) in enumerate(ends)]
    (reader_ids, reader_labels, reader_mask, reader_emb, reader_pos) = reader_batch(self, prefixes, suffixes, suffix_labels, saved, bank, grid, context)
    batch_index = torch.arange(len(ids), device=ids.device)[:, None]
    prediction_positions = starts[:, None] + torch.arange(cfg.life_vlr_latent_steps, device=ids.device)[None]
    if context == 'full':
        with capture_layer(language, layer) as captured:
            output = language(inputs_embeds=reader_emb, position_ids=reader_pos, attention_mask=reader_mask, past_key_values=None, use_cache=False, output_hidden_states=False, output_attentions=False, return_dict=True)
        predicted = captured.pop('hidden')[batch_index, prediction_positions]
        ce = answer_ce(self, output.last_hidden_state, reader_labels)
        del output
    else:
        (formation_rows, formation_embeds) = ([], [])
        for (row, prefix) in enumerate(prefixes):
            controls = prefix.new_full((cfg.life_vlr_latent_steps - 1,), cfg.lvr_id)
            source_ids = torch.cat([prefix, controls])
            embeds = self.model.get_input_embeddings()(source_ids).clone()
            source_image = source_ids.eq(cfg.image_token_id)
            embeds[source_image] = base[row, image[row]].to(embeds.dtype)
            embeds[len(prefix):] = saved[row, :-1].to(embeds.dtype)
            formation_rows.append(source_ids)
            formation_embeds.append(embeds)
        (source_ids, source_emb, source_mask, _) = pack(formation_rows, formation_embeds, cfg.pad_token_id or 0)
        source_pos = _full_position_ids(self, source_ids, source_mask, grid, None, None, None)
        with capture_layer(language, layer) as captured:
            source_output = language(inputs_embeds=source_emb, position_ids=source_pos, attention_mask=source_mask, past_key_values=None, use_cache=False, output_hidden_states=False, output_attentions=False, return_dict=True)
        predicted = captured.pop('hidden')[batch_index, prediction_positions]
        del source_output, source_emb, formation_embeds
        self.model.rope_deltas = None
        output = language(inputs_embeds=reader_emb, position_ids=reader_pos, attention_mask=reader_mask, past_key_values=None, use_cache=False, output_hidden_states=False, output_attentions=False, return_dict=True)
        ce = answer_ce(self, output.last_hidden_state, reader_labels)
        del output
    energy = torch.stack([offspace_energy(value, basis) for (value, basis) in zip(predicted, bbox_bases)])
    ground = energy.mean()
    attention_energy = torch.stack([offspace_energy(value.detach(), basis) for (value, basis) in zip(predicted, attention_bases)]).mean()
    self._last_life_vlr_layer = layer
    self._last_life_vlr_csim = cosine
    self._last_life_vlr_step_energy = energy.detach().mean(0)
    self._last_life_vlr_diagnostics = dict(context=context, batch_rows=len(ids), reader_max_length=reader_ids.shape[1], reader_image_tokens=int((reader_ids.eq(cfg.image_token_id) & reader_mask.bool()).sum()), full_formation_replay=1, gradient_passes=1 if context == 'full' else 2, bbox_selected_tokens=sum(selected_counts), feedback_requires_grad=int(saved.requires_grad), formation_prediction_requires_grad=int(predicted.requires_grad))
    return ManifoldOutput(loss=ce + cfg.life_vlr_ground_weight * ground, loss_ce=ce, loss_lvr=ground, attention_offspace=attention_energy.detach(), latent_norm=predicted.detach().float().norm(dim=-1).mean(), adjacent_cosine=F.cosine_similarity(predicted[:, 1:].detach().float(), predicted[:, :-1].detach().float(), dim=-1).mean(), image_attention_mass=masses.mean(), bbox_rank=predicted.new_tensor([u.shape[1] for u in bbox_bases], dtype=torch.float32).mean(), attention_rank=predicted.new_tensor([u.shape[1] for u in attention_bases], dtype=torch.float32).mean())

@torch.no_grad()
def generate_combo(self, input_ids, context, **kwargs):
    cfg = self.config
    if self.training or input_ids is None or input_ids.shape[0] != 1 or (context not in CONTEXTS):
        raise ValueError('LIFE-VLR generation requires eval mode, one image-question pair, and a supported readout context')
    for key in ('past_key_values', 'inputs_embeds', 'position_ids', 'rope_deltas', 'cache_position', 'labels', 'roi_token_groups', 'lvr_tokens', 'lvr_tokens_thw', 'pixel_values_videos', 'video_grid_thw'):
        if kwargs.get(key) is not None:
            raise ValueError(f'Inference requires fresh full image/question inputs without {key}')
        kwargs.pop(key, None)
    mask = kwargs.pop('attention_mask', torch.ones_like(input_ids))
    (pixels, grid) = (kwargs.pop('pixel_values', None), kwargs.pop('image_grid_thw', None))
    if pixels is None or grid is None or len(grid) < 1 or (context != 'full' and len(grid) != 1):
        raise ValueError('Formation needs original still images; restricted readers require one image')
    original = input_ids[0, mask[0].bool()]
    if bool(original.eq(cfg.lvr_id).any()) or bool(original.eq(cfg.lvr_end_id).any()):
        raise ValueError('Do not pass an existing latent/answer sequence')
    already_started = int(original[-1]) == cfg.lvr_start_id
    if not already_started:
        original = torch.cat([original, original.new_tensor([cfg.lvr_start_id])])
    if int(original.eq(cfg.lvr_start_id).sum()) != 1:
        raise ValueError('Prompt must end at its single lvr_start')
    base = _prepare_base_embeddings(self, original[None], None, pixels, None, grid, None).detach()
    (saved, _, masses, layer, _) = cache_latents(self, [original], [base[0]], grid)
    prefix = reader_prefix(prompt_config(cfg), original, context)
    steps = cfg.life_vlr_latent_steps
    reader_ids = torch.cat([prefix, prefix.new_full((steps,), cfg.lvr_id), prefix.new_tensor([cfg.lvr_end_id])])[None]
    visual = None if context == 'question_latent' else base[original[None].eq(cfg.image_token_id)].detach()
    embeds = reader_embeddings(self, reader_ids, torch.ones_like(reader_ids), [list(range(len(prefix), len(prefix) + steps))], saved, visual)
    generation = kwargs.get('generation_config') or self.generation_config
    if int(kwargs.get('num_beams', generation.num_beams)) != 1 or int(kwargs.get('num_return_sequences', generation.num_return_sequences)) != 1:
        raise ValueError('LIFE-VLR inference supports a single greedy or sampled answer')
    if kwargs.get('return_dict_in_generate', generation.return_dict_in_generate):
        raise ValueError('LIFE-VLR generation returns token IDs')
    for key in ('decoding_strategy', 'lvr_steps', 'criterion', 'lvr_end_threshold', 'use_cache'):
        kwargs.pop(key, None)
    controls = ([cfg.lvr_start_id] if not already_started else []) + [cfg.lvr_id] * steps + [cfg.lvr_end_id]
    budget = int(kwargs.pop('max_new_tokens', generation.max_new_tokens or 512))
    if budget <= len(controls):
        raise ValueError('Leave answer tokens after the latent controls')
    kwargs['max_new_tokens'] = budget - len(controls)
    suppress = kwargs.pop('suppress_tokens', None)
    suppress = getattr(generation, 'suppress_tokens', None) or [] if suppress is None else suppress
    kwargs['suppress_tokens'] = sorted(set(suppress) | {cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_end_id, cfg.lvr_latent_end_id})
    injected = []

    def inject(module, args, forward_kwargs):
        cache = forward_kwargs.get('past_key_values')
        if cache is not None and cache.get_seq_length() > 0:
            return
        if injected or forward_kwargs['inputs_embeds'].shape != embeds.shape:
            raise RuntimeError('Expected one fresh context-specific answer prefill')
        injected.append(1)
        return (args, {**forward_kwargs, 'inputs_embeds': embeds})
    handle = self.model.language_model.register_forward_pre_hook(inject, with_kwargs=True)
    head_handle = self.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:],))
    self.model.rope_deltas = None
    try:
        generated = Qwen2_5_VLForConditionalGeneration.generate(self, input_ids=reader_ids, attention_mask=torch.ones_like(reader_ids), pixel_values=None, image_grid_thw=None if context == 'question_latent' else grid, use_cache=True, **kwargs)
        if injected != [1]:
            raise RuntimeError('The answer reader did not receive actual projected feedbacks')
        self._last_life_vlr_generation = dict(context=context, formation_layer=layer, uses_bbox=False, latent_steps=steps, beta=cfg.life_vlr_beta, image_attention_mass=float(masses.mean()))
        return torch.cat([input_ids, input_ids.new_tensor([controls]), generated[:, reader_ids.shape[1]:]], dim=1)
    finally:
        head_handle.remove()
        handle.remove()
        self.model.rope_deltas = None
