from collections import Counter
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from transformers.utils import ModelOutput
from life_vlr.geometry import choose_formation_layer, visual_basis, norm_preserving_feedback, region_ground_loss

@dataclass
class MonetOutput(ModelOutput):
    loss: object = None
    logits: object = None
    hidden_states: object = None
    ce_patch_pos: object = None
    ce_patch_vec: object = None
    latent_embeds: object = None
    loss_dict: object = None
    mean_emphasize_acc: object = None
    life_vlr_ground_loss: object = None
    life_vlr_formation_counts: object = None
    life_vlr_formation_layers: object = None
    life_vlr_source_positions: object = None

def pattern_bounds(row, pattern):
    needle = row.new_tensor(pattern)
    if not len(needle) or len(row) < len(needle):
        raise ValueError('Missing MONET assistant marker')
    found = (row.unfold(0, len(needle), 1) == needle).all(-1).nonzero()
    if not len(found):
        raise ValueError('Missing MONET assistant marker')
    start = int(found[0, 0])
    return (start, start + len(needle))

def blocks(row, token):
    groups = []
    for pos in row.eq(token).nonzero().flatten().tolist():
        if not groups or pos != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(pos)
    return groups

def flatten_vision(result):
    pooled = getattr(result, 'pooler_output', result)
    if isinstance(pooled, torch.Tensor):
        return pooled
    if isinstance(pooled, (tuple, list)):
        return torch.cat(list(pooled), dim=0)
    raise TypeError('Unsupported native visual feature output')

def raw_hidden(value):
    return value[0] if isinstance(value, (tuple, list)) else value

class NativeMonetMixin:

    def __init__(self, config):
        config.training_variant = self.monet_variant
        config.vocab_size = config.text_config.vocab_size
        if config.text_config.attention_dropout:
            raise ValueError('MONET native rollout requires attention_dropout=0')
        defaults = dict(life_vlr_beta=0.2, life_vlr_top_k=128, life_vlr_region_rank=16, life_vlr_projection_rank=16, life_vlr_region_max_tokens=128, life_vlr_formation_layer_counts={}, life_vlr_formation_layer_mode=None, life_vlr_completed_updates=0, life_vlr_stage_layer_counts={}, monet_ce_chunk_size=256)
        for (key, value) in defaults.items():
            if not hasattr(config, key):
                setattr(config, key, value)
        metadata = dict(getattr(config, 'training', {}) or {})
        metadata.update(mask_policy='helper_visible_formation_helper_pruned_reader_fresh_native_state' if config.model_type == 'qwen3_5' else 'native_full_attention_4d_helper_mask', latent_feedback='origin_detached_previous_latent_inputs', alignment='MONET_all_layers_cosine', native_family=config.model_type, attention_observer_policy='source_full_else_nearest_previous_full_else_first_following_full', formation_cache_policy='fresh_prefix_replay' if config.model_type == 'qwen3_5' else 'native_kv')
        config.training = metadata
        super().__init__(config)
        config.architectures = [type(self).__name__]
        self.model.visual.requires_grad_(False)
        self._monet_pending = Counter()
        self._monet_capture = False
        (self._monet_raw, self._monet_query, self._monet_rope) = ({}, {}, {})
        for (index, layer) in enumerate(self.model.language_model.layers):
            layer.register_forward_hook(self._raw_hook(index + 1))
            attention = getattr(layer, 'self_attn', None)
            if attention is not None:
                attention.register_forward_pre_hook(self._rope_hook(index + 1), with_kwargs=True)
                attention.q_norm.register_forward_hook(self._query_hook(index + 1))

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def pop_life_vlr_formation_counts(self):
        result = dict(self._monet_pending)
        self._monet_pending.clear()
        return result

    def _raw_hook(self, number):

        def hook(module, args, output):
            if self._monet_capture:
                self._monet_raw[number] = raw_hidden(output)[0, -1].clone()
        return hook

    def _rope_hook(self, number):

        def hook(module, args, kwargs):
            if self._monet_capture:
                self._monet_rope[number] = tuple((x[:, -1:].detach().clone() for x in kwargs['position_embeddings']))
        return hook

    def _query_hook(self, number):

        def hook(module, args, output):
            if self._monet_capture:
                self._monet_query[number] = output[:, -1:].transpose(1, 2).detach().clone()
        return hook

    @torch.no_grad()
    def _encode(self, pixels, grids):
        result = self.model.get_image_features(pixels, grids, return_dict=True)
        features = flatten_vision(result).detach()
        deep = getattr(result, 'deepstack_features', None) if self.config.model_type == 'qwen3_vl' else None
        return (features, [value.detach() for value in deep] if deep is not None else None)

    def _positions(self, ids, emb, mask, grids):
        self.model.rope_deltas = None
        pos = self.model.compute_3d_position_ids(input_ids=ids, inputs_embeds=emb, image_grid_thw=grids, attention_mask=mask, past_key_values=None, mm_token_type_ids=ids.eq(self.config.image_token_id).long())
        text = (mask.long().cumsum(-1) - 1).masked_fill(~mask.bool(), 0)
        if pos is None:
            pos = text[None].expand(3, -1, -1)
        return torch.cat([text[None], pos[-3:]], dim=0)

    def _call(self, ids, emb, mask, pos, deep=None, cache=None, use_cache=False, hidden=False, start=0):
        if isinstance(mask, torch.Tensor) and mask.ndim == 4 and (mask.dtype == torch.bool):
            mask = torch.zeros(mask.shape, device=emb.device, dtype=emb.dtype).masked_fill(~mask.to(emb.device), torch.finfo(emb.dtype).min)
        kwargs = {}
        if self.config.model_type == 'qwen3_vl' and deep is not None:
            kwargs.update(visual_pos_masks=ids.eq(self.config.image_token_id), deepstack_visual_embeds=deep)
        call_kwargs = dict(inputs_embeds=emb, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=use_cache, cache_position=torch.arange(start, start + emb.shape[1], device=emb.device), output_hidden_states=hidden, output_attentions=False, return_dict=True, **kwargs)
        if self.config.model_type == 'qwen3_5' and self.training and torch.is_grad_enabled() and use_cache and (cache is None):
            from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

            def replay(**values):
                modules = [(m, m.gradient_checkpointing) for m in self.language_model.modules() if hasattr(m, 'gradient_checkpointing')]
                try:
                    for (module, _) in modules:
                        module.gradient_checkpointing = False
                    return self.language_model(**values)
                finally:
                    for (module, enabled) in modules:
                        module.gradient_checkpointing = enabled
            with set_checkpoint_early_stop(False):
                return checkpoint(replay, use_reentrant=False, **call_kwargs)
        return self.language_model(**call_kwargs)

    @torch.no_grad()
    def _basis(self, layer, cache, original_positions, features, mask):
        full = [i + 1 for (i, block) in enumerate(self.language_model.layers) if getattr(block, 'self_attn', None) is not None]
        previous = [index for index in full if index <= layer]
        observer = previous[-1] if previous else full[0]
        attention = self.language_model.layers[observer - 1].self_attn
        if self.config.model_type == 'qwen3_vl':
            from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        query = self._monet_query[observer]
        query = apply_rotary_pos_emb(query, query, *self._monet_rope[observer])[0]
        if hasattr(cache, 'layers'):
            keys = cache.layers[observer - 1].keys
        elif hasattr(cache, 'key_cache'):
            keys = cache.key_cache[observer - 1]
        else:
            keys = cache[observer - 1][0]
        with torch.autocast(device_type=query.device.type, enabled=False):
            (heads, kv) = (query.shape[1], keys.shape[1])
            q = query.float().reshape(1, kv, heads // kv, 1, attention.head_dim)
            scores = torch.einsum('bkgtd,bksd->bkgts', q, keys.float()).reshape(1, heads, -1)
            weights = (scores * attention.scaling).masked_fill(~mask[:, None].bool(), -float('inf')).softmax(-1).mean(1)[0]
        weights = weights[original_positions]
        order = weights.argsort(descending=True, stable=True)[:self.config.life_vlr_top_k]
        basis = visual_basis(features[order], self.config.life_vlr_projection_rank, weights[order])
        return (basis, original_positions[order].cpu().tolist())

    def _prepare(self, ids, mask, pixels, grids):
        emb = self.get_input_embeddings()(ids)
        image = ids.eq(self.config.image_token_id)
        deep = None
        if pixels is not None:
            (features, deep) = self._encode(pixels, grids)
            if int(image.sum()) != len(features):
                raise ValueError('Native image placeholders/features disagree')
            emb = emb.masked_scatter(image[..., None].expand_as(emb), features.to(emb))
        elif bool(image.any()):
            raise ValueError('Image tokens require native visual pixels')
        (pieces, offset, grid_offset) = ([], 0, 0)
        merge = self.config.vision_config.spatial_merge_size
        sizes = [] if grids is None else (grids.prod(-1) // (merge * merge)).tolist()
        for row in image:
            (count, end) = (int(row.sum()), grid_offset)
            total = 0
            while total < count and end < len(sizes):
                total += int(sizes[end])
                end += 1
            if total != count:
                raise ValueError('Image grids do not match sample-preserving visual tokens')
            pieces.append((None if grids is None or end == grid_offset else grids[grid_offset:end], None if deep is None else [x[offset:offset + count] for x in deep]))
            offset += count
            grid_offset = end
        if grid_offset != len(sizes):
            raise ValueError('Unused native image grids')
        return (emb, pieces)

    def _regions(self, groups, supplied, pixels, grids, counts):
        if not self.training or self.monet_variant != 'life_vlr':
            return None
        if not any(groups):
            return [[] for _ in groups]
        if supplied is not None:
            regions = [[value.detach() for value in sample] for sample in supplied]
        else:
            if pixels is None or grids is None or counts is None:
                raise ValueError('MONET life_vlr formation requires corresponding assistant-region targets')
            (features, _) = self._encode(pixels, grids)
            merge = self.config.vision_config.spatial_merge_size
            encoded = features.split((grids.prod(-1) // (merge * merge)).tolist())
            (regions, cursor) = ([], 0)
            for sample in counts:
                region = []
                for count in sample:
                    if int(count) <= 0:
                        raise ValueError('Each latent block requires a region image')
                    region.append(torch.cat(encoded[cursor:cursor + int(count)]))
                    cursor += int(count)
                regions.append(region)
            if cursor != len(encoded):
                raise ValueError('Region counts do not match native visual targets')
        if len(regions) != len(groups) or any((len(r) != len(g) for (r, g) in zip(regions, groups))):
            raise ValueError("Region targets must match every sample's latent blocks")
        return regions

    def _helper_keep(self, row):
        keep = torch.ones_like(row, dtype=torch.bool)
        (_, after) = pattern_bounds(row, self.config.answer_start_pattern)
        start_id = getattr(self.config, 'vision_start_token_id', None)
        end_id = getattr(self.config, 'vision_end_token_id', None)
        cursor = after
        while cursor < len(row):
            if int(row[cursor]) == start_id:
                ends = row[cursor + 1:].eq(end_id).nonzero().flatten()
                if not len(ends):
                    raise ValueError('Unclosed helper-image span')
                end = cursor + 1 + int(ends[0])
                keep[cursor:end + 1] = False
                cursor = end + 1
            else:
                cursor += 1
        return keep

    def _regular(self, ids, mask, emb, pieces, attention_mask_4d, ce_patch_pos, ce_patch_vec, alignment_poss, need_hidden):
        (states, hidden, maps) = ([], [], [])
        for b in range(len(ids)):
            length = int(mask[b].sum())
            if not bool(mask[b, :length].all()) or bool(mask[b, length:].any()):
                raise ValueError('MONET training supports right-padded samples')
            (row, value) = (ids[b:b + 1, :length], emb[b:b + 1, :length].clone())
            if ce_patch_pos is not None:
                value[0, ce_patch_pos[b]] = ce_patch_vec[b].to(value)
            (grids, deep) = pieces[b]
            keep = torch.ones(length, device=ids.device, dtype=torch.bool)
            if self.config.model_type == 'qwen3_5' and attention_mask_4d is not None:
                keep = self._helper_keep(row[0])
                image_starts = row[0].eq(self.config.vision_start_token_id).nonzero().flatten()
                if grids is not None:
                    grids = grids[keep[image_starts]]
                    if not len(grids):
                        grids = None
                (row, value) = (row[:, keep], value[:, keep])
            positions = keep.nonzero().flatten()
            mapping = {int(old): new for (new, old) in enumerate(positions.tolist())}
            fresh_mask = torch.ones_like(row)
            pos = self._positions(row, value, fresh_mask, grids)
            native_mask = fresh_mask
            if attention_mask_4d is not None and self.config.model_type != 'qwen3_5':
                native_mask = attention_mask_4d['full_attention'][b:b + 1, :, :length, :length]
            output = self._call(row, value, native_mask, pos, deep, hidden=need_hidden)
            states.append(output.last_hidden_state[0])
            maps.append(mapping)
            if need_hidden:
                if output.hidden_states is None:
                    raise RuntimeError('Native decoder did not return requested all-layer states')
                selected = list(range(len(row[0]))) if alignment_poss is None else [mapping[p] for p in alignment_poss[b]]
                hidden.append(torch.stack([x[0, selected] for x in output.hidden_states]))
        return (states, hidden, maps)

    def _ce(self, states, labels, maps, emphasize, factor, accuracy):
        (features, targets, weights, acc_positions) = ([], [], [], [])
        for (b, (state, mapping)) in enumerate(zip(states, maps)):
            original = list(mapping)
            target = labels[b, original][1:]
            valid = target.ne(-100)
            features.append(state[:-1][valid])
            targets.append(target[valid])
            weight = state.new_ones(len(target), dtype=torch.float32)
            acc = torch.zeros_like(target, dtype=torch.bool)
            for old in [] if emphasize is None else emphasize[b]:
                if old in mapping and mapping[old] > 0:
                    weight[mapping[old] - 1] = float(factor)
                    acc[mapping[old] - 1] = True
            weights.append(weight[valid])
            acc_positions.append(acc[valid])
        (features, targets) = (torch.cat(features), torch.cat(targets))
        (weights, acc_positions) = (torch.cat(weights), torch.cat(acc_positions))
        if not len(targets):
            return (states[0].sum() * 0, 0.0 if accuracy else None)
        total = features.sum() * 0
        (correct, count) = (0, int(acc_positions.sum()))
        chunk = int(self.config.monet_ce_chunk_size)
        for start in range(0, len(features), chunk):
            (values, target, weight) = (features[start:start + chunk], targets[start:start + chunk], weights[start:start + chunk])

            def loss_chunk(value, target=target, weight=weight):
                logits = self.lm_head(value).float()
                return (F.cross_entropy(logits, target, reduction='none') * weight).sum()
            if self.training and torch.is_grad_enabled() and values.requires_grad:
                from torch.utils.checkpoint import checkpoint
                total = total + checkpoint(loss_chunk, values, use_reentrant=False)
            else:
                total = total + loss_chunk(values)
            if accuracy:
                with torch.no_grad():
                    selected = acc_positions[start:start + chunk]
                    prediction = self.lm_head(values).argmax(-1)
                    correct += int(((prediction == target) & selected).sum())
        return (total / weights.sum().clamp_min(1), correct / max(count, 1) if accuracy else None)

    def _latent(self, ids, mask, emb, pieces, attention_mask_4d, regions, output_hidden):
        grouped = [blocks(row, self.config.latent_token_id) for row in ids]
        depth = len(self.language_model.layers)
        life_vlr = self.monet_variant == 'life_vlr'
        (states, patches, vectors, saved_hidden, latent_states) = ([], [], [], [], [])
        (losses, counts, chosen, sources) = ([], Counter(), [], [])
        self._monet_capture = life_vlr
        for b in range(len(ids)):
            length = int(mask[b].sum())
            (row, dynamic) = (ids[b:b + 1, :length], emb[b:b + 1, :length])
            sample_mask = mask[b:b + 1, :length]
            (grids, deep) = pieces[b]
            pos_ids = self._positions(row, dynamic, sample_mask, grids)
            (answer_start, answer_end) = pattern_bounds(row[0], self.config.answer_start_pattern)
            original = row[0, :answer_start].eq(self.config.image_token_id).nonzero().flatten()
            original_features = dynamic[0, original].detach()
            image_indices = row[0].eq(self.config.image_token_id).nonzero().flatten()
            (chunks, selected_hidden, sample_pos, sample_vec, sample_layers, sample_sources) = ([], [], [], [], [], [])
            (cache, latest) = (None, None)

            def run(start, end, value=None, ignore_4d=False, hidden=False):
                nonlocal cache, latest, dynamic
                if end <= start:
                    return None
                if value is not None:
                    dynamic = dynamic.clone()
                    dynamic[:, start:end] = value
                if self.config.model_type == 'qwen3_5':
                    latest = self._call(row[:, :end], dynamic[:, :end].clone(), sample_mask[:, :end], pos_ids[:, :, :end], use_cache=True, hidden=hidden)
                    cache = latest.past_key_values
                    chunks.append(latest.last_hidden_state[:, start:end].clone())
                else:
                    native_mask = sample_mask[:, :end]
                    if attention_mask_4d is not None and (not ignore_4d):
                        native_mask = attention_mask_4d['full_attention'][b:b + 1, :, start:end, :end]
                    selected_images = (image_indices >= start) & (image_indices < end)
                    segment_deep = None if deep is None or not bool(selected_images.any()) else [x[selected_images] for x in deep]
                    latest = self._call(row[:, start:end], dynamic[:, start:end], native_mask, pos_ids[:, :, start:end], segment_deep, cache=cache, use_cache=True, hidden=hidden, start=start)
                    cache = latest.past_key_values
                    chunks.append(latest.last_hidden_state)
                return latest

            def between(start, end):
                image_tail = row[0, start:max(start, end - 2)].eq(self.config.image_token_id)
                tail = int(image_tail.int().flip(0).cumprod(0).sum()) if len(image_tail) else 0
                cut = end - 2 - tail if tail else end
                run(start, cut)
                if cut < end:
                    run(cut, end, dynamic[:, cut:end].detach(), ignore_4d=True)
            run(0, answer_end)
            cursor = answer_end
            for (block_index, latent_positions) in enumerate(grouped[b]):
                if latent_positions[0] < cursor:
                    raise ValueError('MONET latents must follow the assistant marker')
                between(cursor, latent_positions[0])
                basis = region_basis = None
                if life_vlr:
                    if self.training:
                        region = regions[b][block_index]
                        layer = choose_formation_layer([self._monet_raw[i] for i in range(1, depth + 1)], region)
                        limit = int(self.config.life_vlr_region_max_tokens)
                        if limit > 0 and len(region) > limit:
                            index = torch.linspace(0, len(region) - 1, limit, device=region.device).round().long()
                            region = region[index]
                        region_basis = visual_basis(region, self.config.life_vlr_region_rank)
                    else:
                        layer = self.config.life_vlr_formation_layer_mode
                        if type(layer) is not int or not 1 <= layer < depth:
                            raise ValueError('LifeVLR cache/eval requires the saved nonfinal formation-layer mode')
                    if not len(original):
                        raise ValueError('LifeVLR projection requires original question-image tokens')
                    (basis, selected) = self._basis(layer, cache, original, original_features, sample_mask[:, :latent_positions[0]])
                    sample_layers.append(layer)
                    sample_sources.append(selected)
                for position in latent_positions:
                    if life_vlr:
                        raw = self._monet_raw[layer]
                        feedback = norm_preserving_feedback(raw, basis, self.config.life_vlr_beta)
                        if region_basis is not None:
                            losses.append(region_ground_loss(raw, region_basis))
                        if self.training:
                            counts[layer] += 1
                    else:
                        feedback = latest.last_hidden_state[0, -1].clone()
                    sample_pos.append(position)
                    sample_vec.append(feedback)
                    step = run(position, position + 1, feedback.detach()[None, None], ignore_4d=True, hidden=output_hidden)
                    if output_hidden:
                        selected_hidden.append(torch.stack([value[0, -1] for value in step.hidden_states]))
                    cursor = position + 1
            between(cursor, length)
            states.append(torch.cat(chunks, dim=1)[0])
            patches.append(sample_pos)
            vectors.append(torch.stack(sample_vec) if sample_vec else emb.new_empty((0, emb.shape[-1])))
            saved_hidden.append(torch.stack(selected_hidden, dim=1) if selected_hidden else emb.new_empty((depth + 1, 0, emb.shape[-1])))
            latent_states.append(states[-1][sample_pos].detach())
            chosen.append(sample_layers)
            sources.append(sample_sources)
        self._monet_pending.update(counts)
        ground = torch.stack(losses).mean() if losses else emb.sum() * 0
        return MonetOutput(loss=emb.sum() * 0, ce_patch_pos=patches, ce_patch_vec=vectors, hidden_states=saved_hidden if output_hidden else None, latent_embeds=latent_states, life_vlr_ground_loss=ground, life_vlr_formation_counts=dict(counts), life_vlr_formation_layers=chosen, life_vlr_source_positions=sources, loss_dict={})

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, image_grid_thw=None, labels=None, attention_mask_4d=None, latent_mode=False, loss_type=None, ce_patch_pos=None, ce_patch_vec=None, alignment_poss=None, teacher_hidden_states_for_alignment=None, output_hidden_states=False, ce_emphasize_poss=None, ce_emphasize_factor=1.0, compute_emphasize_acc=False, life_vlr_region_features=None, life_vlr_region_pixel_values=None, life_vlr_region_grid_thw=None, life_vlr_region_counts=None, mm_token_type_ids=None, output_latent_embeds=False, past_key_values=None, position_ids=None, inputs_embeds=None, **kwargs):
        if input_ids is None or past_key_values is not None or inputs_embeds is not None:
            raise ValueError('Native MONET training/cache requires fresh input_ids, no external cache/embeddings')
        if kwargs.get('pixel_values_videos') is not None:
            raise ValueError('MONET native training currently supports image samples')
        if position_ids is not None:
            raise ValueError('Native MONET rebuilds mRoPE from each actual input layout')
        if latent_mode and self.training and self.language_model.gradient_checkpointing:
            raise ValueError('Disable language gradient checkpointing during MONET latent formation')
        if (ce_patch_pos is None) != (ce_patch_vec is None):
            raise ValueError('ce_patch_pos and ce_patch_vec must be provided together')
        if attention_mask_4d is not None and (not isinstance(attention_mask_4d, dict) or 'full_attention' not in attention_mask_4d):
            raise ValueError('MONET helper mask must contain full_attention')
        mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        losses = list(loss_type or [])
        try:
            (emb, pieces) = self._prepare(input_ids, mask, pixel_values, image_grid_thw)
            if latent_mode:
                grouped = [blocks(row, self.config.latent_token_id) for row in input_ids]
                regions = self._regions(grouped, life_vlr_region_features, life_vlr_region_pixel_values, life_vlr_region_grid_thw, life_vlr_region_counts)
                return self._latent(input_ids, mask, emb, pieces, attention_mask_4d, regions, output_hidden_states)
            need_hidden = output_hidden_states or 'alignment' in losses
            (states, hidden, maps) = self._regular(input_ids, mask, emb, pieces, attention_mask_4d, ce_patch_pos, ce_patch_vec, alignment_poss, need_hidden)
            (loss_dict, acc) = ({}, None)
            zero = states[0].sum() * 0
            loss = zero
            if 'ce' in losses:
                if labels is None:
                    raise ValueError('MONET CE requires labels')
                (loss, acc) = self._ce(states, labels, maps, ce_emphasize_poss, ce_emphasize_factor, compute_emphasize_acc)
                loss_dict['ce'] = loss
            if 'alignment' in losses:
                if teacher_hidden_states_for_alignment is None or alignment_poss is None:
                    raise ValueError('MONET all-layer alignment requires teacher states and positions')
                aligned = []
                for (student, teacher) in zip(hidden, teacher_hidden_states_for_alignment):
                    if student.shape != teacher.shape:
                        raise ValueError(f'Teacher/student all-layer shapes differ: {teacher.shape} vs {student.shape}')
                    aligned.append((1 - F.cosine_similarity(teacher.to(student), student, dim=1)).mean())
                loss_dict['alignment'] = torch.stack(aligned).mean() if aligned else zero
            return MonetOutput(loss=loss, loss_dict=loss_dict, hidden_states=hidden if output_hidden_states else None, mean_emphasize_acc=acc)
        finally:
            self._monet_capture = False
            self._monet_raw.clear()
            self._monet_query.clear()
            self._monet_rope.clear()
            self.model.rope_deltas = None

    def generate(self, *args, **kwargs):
        raise RuntimeError('This add-only entry implements MONET training/cache; use a separately validated native MONET decoder for evaluation')
