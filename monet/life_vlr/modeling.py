from collections import Counter
import torch
from torch import nn
from backbone.modeling_qwen2_5_vl_monet import Qwen2_5_VLForConditionalGeneration as _OriginalCausalLM, Qwen2_5_VLModel as _OriginalModel, Qwen2_5_VLModelOutputWithPast, Qwen2_5_VLPreTrainedModel, apply_multimodal_rotary_pos_emb, repeat_kv
from .geometry import choose_formation_layer, norm_preserving_feedback, region_ground_loss, visual_basis

def _pattern_bounds(row, pattern):
    if not pattern:
        raise ValueError('The model configuration must define answer_start_pattern')
    needle = row.new_tensor(pattern)
    if len(row) >= len(needle):
        found = (row.unfold(0, len(needle), 1) == needle).all(-1).nonzero()
        if len(found):
            start = int(found[0, 0])
            return (start, start + len(needle))
    raise ValueError('The input must contain an assistant-start marker')

def _block_positions(row, latent_id):
    positions = (row == latent_id).nonzero().flatten().tolist()
    blocks = []
    for pos in positions:
        if not blocks or pos != blocks[-1][-1] + 1:
            blocks.append([])
        blocks[-1].append(pos)
    return blocks

class MonetLifeVLRModel(_OriginalModel):

    def __init__(self, config):
        super().__init__(config)
        self._life_vlr_capture = False
        self._life_vlr_raw = {}
        self._life_vlr_queries = {}
        self._life_vlr_pending = Counter()
        self._life_vlr_diagnostics = {}
        for (index, layer) in enumerate(self.language_model.layers):
            layer.register_forward_hook(self._raw_hook(index))
            layer.self_attn.register_forward_pre_hook(self._query_hook(index), with_kwargs=True)

    def _raw_hook(self, index):

        def hook(module, args, output):
            if self._life_vlr_capture:
                self._life_vlr_raw[index] = output[0][0, -1].clone()
        return hook

    def _query_hook(self, index):

        def hook(module, args, kwargs):
            if not self._life_vlr_capture:
                return
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            (cos, sin) = kwargs['position_embeddings']
            mask = kwargs.get('attention_mask')
            if mask is not None:
                mask = mask[:, None, None, :].bool() if mask.ndim == 2 else mask[..., -1:, :]
            self._life_vlr_queries[index] = (hidden[:, -1:].detach().clone(), cos[..., -1:, :].detach().clone(), sin[..., -1:, :].detach().clone(), mask.detach().clone() if mask is not None else None)
        return hook

    @torch.no_grad()
    def _image_basis(self, layer, cache, original_positions, image_features):
        attention = self.language_model.layers[layer - 1].self_attn
        if attention.sliding_window is not None:
            raise ValueError('LifeVLR formation layer must use full attention')
        (hidden, cos, sin, mask) = self._life_vlr_queries[layer - 1]
        query = attention.q_proj(hidden).view(1, 1, attention.num_heads, attention.head_dim).transpose(1, 2)
        (query, _) = apply_multimodal_rotary_pos_emb(query, query, cos, sin, attention.rope_scaling['mrope_section'])
        keys = cache[layer - 1][0]
        keys = repeat_kv(keys, attention.num_key_value_groups)
        with torch.autocast(device_type=keys.device.type, enabled=False):
            scores = query.float() @ keys.float().transpose(-2, -1) * attention.scaling
            if mask is not None:
                mask = mask[..., :keys.shape[-2]]
                scores = scores.masked_fill(~mask, -float('inf')) if mask.dtype == torch.bool else scores + mask.float()
            weights = scores.softmax(-1).mean(1)[0, 0]
        positions = original_positions.to(weights.device)
        if len(positions) == 0 or int(positions.max()) >= len(weights):
            raise ValueError('Visual-subspace feedback requires visible question-image tokens in the native KV cache')
        image_weights = weights[positions]
        visible = torch.isfinite(image_weights) & image_weights.gt(0)
        positions = positions[visible]
        image_weights = image_weights[visible]
        features = image_features[visible.to(image_features.device)]
        if len(positions) == 0:
            raise ValueError('No question-image tokens are visible from the selected formation query')
        order = image_weights.argsort(descending=True, stable=True)[:int(self.config.life_vlr_top_k)]
        basis = visual_basis(features[order.to(features.device)], self.config.life_vlr_projection_rank, image_weights[order].to(features.device))
        return (basis, positions[order].detach().cpu().tolist())

    def _region_features(self, supplied, pixels, grids, counts, blocks):
        if not self.training:
            return None
        if supplied is not None:
            regions = [[value.detach() for value in sample] for sample in supplied]
        else:
            if pixels is None or grids is None or counts is None:
                if any(blocks):
                    raise ValueError('Layer selection and grounding require detached region features or region pixels, grids, and counts')
                return [[] for _ in blocks]
            if len(counts) != len(blocks):
                raise ValueError('Region image counts must have one entry per sample')
            with torch.no_grad():
                encoded = list(self.get_image_features(pixels, grids))
            if sum((sum(sample) for sample in counts)) != len(encoded):
                raise ValueError('Region image counts do not match encoded region images')
            (regions, cursor) = ([], 0)
            for sample in counts:
                group = []
                for count in sample:
                    if int(count) <= 0:
                        raise ValueError('Every latent block needs at least one region image')
                    group.append(torch.cat(encoded[cursor:cursor + int(count)]).detach())
                    cursor += int(count)
                regions.append(group)
        if len(regions) != len(blocks):
            raise ValueError('Region targets must match the sample count')
        for (sample_regions, sample_blocks) in zip(regions, blocks):
            if len(sample_regions) != len(sample_blocks):
                raise ValueError("Region targets must match each sample's latent block count")
            for features in sample_regions:
                if features.ndim != 2 or not len(features) or features.shape[1] != self.config.text_config.hidden_size:
                    raise ValueError('Region features must be nonempty [tokens, text_hidden_size]')
        return regions

    def forward(self, input_ids=None, attention_mask=None, attention_mask_4d=None, position_ids=None, inputs_embeds=None, latent_mode=False, life_vlr_region_features=None, life_vlr_region_pixel_values=None, life_vlr_region_grid_thw=None, life_vlr_region_counts=None, **kwargs):
        if not latent_mode:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, attention_mask_4d=attention_mask_4d, position_ids=position_ids, inputs_embeds=inputs_embeds, latent_mode=False, **kwargs)
        if input_ids is None:
            raise ValueError('LIFE-VLR latent formation requires input_ids')
        if self.training and self.language_model.gradient_checkpointing:
            raise ValueError('Disable gradient checkpointing during the native-cache latent forward')
        if kwargs.get('past_key_values') is not None:
            raise ValueError('LIFE-VLR latent formation requires a fresh per-sample KV cache')
        if kwargs.get('pixel_values_videos') is not None:
            raise ValueError('LifeVLR currently supports image examples, not video examples')
        output_hidden = bool(kwargs.get('output_hidden_states', False))
        output_attentions = bool(kwargs.get('output_attentions', False))
        (pixels, grids) = (kwargs.get('pixel_values'), kwargs.get('image_grid_thw'))
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if pixels is not None:
            image_embeds = torch.cat(self.get_image_features(pixels, grids), dim=0)
            image_mask = input_ids.eq(self.config.image_token_id)
            if int(image_mask.sum()) != len(image_embeds):
                raise ValueError('Image features and image tokens do not match')
            inputs_embeds = inputs_embeds.masked_scatter(image_mask[..., None].expand_as(inputs_embeds), image_embeds.to(inputs_embeds))
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if position_ids is None:
            (position_ids, self.rope_deltas) = self.get_rope_index(input_ids, grids, None, attention_mask=attention_mask)
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        blocks = [_block_positions(row, self.config.latent_token_id) for row in input_ids]
        regions = self._region_features(life_vlr_region_features, life_vlr_region_pixel_values, life_vlr_region_grid_thw, life_vlr_region_counts, blocks)
        n_layers = len(self.language_model.layers)
        fixed_layer = getattr(self.config, 'life_vlr_formation_layer_mode', None)
        if not self.training and any(blocks) and (fixed_layer is None or not 1 <= int(fixed_layer) < n_layers):
            raise ValueError('LifeVLR eval/cache needs a saved nonfinal life_vlr_formation_layer_mode')
        (batch_size, seq_len, hidden_size) = inputs_embeds.shape
        (all_states, caches, patch_positions, patch_vectors, all_hidden) = ([], [], [], [], [])
        (losses, counts, chosen_layers, source_indices) = ([], Counter(), [], [])
        self._life_vlr_capture = True
        try:
            for b in range(batch_size):
                (answer_start, answer_end) = _pattern_bounds(input_ids[b], self.config.answer_start_pattern)
                original_positions = (input_ids[b, :answer_start] == self.config.image_token_id).nonzero().flatten()
                original_features = inputs_embeds[b, original_positions].detach()
                (state_chunks, sample_hidden, cache) = ([], [], None)
                (sample_positions, sample_vectors, sample_layers, sample_sources) = ([], [], [], [])

                def run(start, end, embedding=None, ignore_4d=False, need_hidden=False):
                    nonlocal cache
                    if end <= start:
                        return None
                    value = inputs_embeds[b:b + 1, start:end] if embedding is None else embedding
                    if attention_mask_4d is not None and (not ignore_4d):
                        mask = {name: matrix[b:b + 1, :, start:end, :end] for (name, matrix) in attention_mask_4d.items()}
                    else:
                        mask = attention_mask[b:b + 1, :end]
                    out = self.language_model(inputs_embeds=value, position_ids=position_ids[:, b:b + 1, start:end], attention_mask=mask, past_key_values=cache, cache_position=torch.arange(start, end, device=value.device), use_cache=True, output_hidden_states=need_hidden, output_attentions=output_attentions, return_dict=True)
                    cache = out.past_key_values
                    state_chunks.append(out.last_hidden_state)
                    return out

                def run_between(start, end):
                    image_tail = input_ids[b, start:max(start, end - 2)].eq(self.config.image_token_id)
                    tail = int(image_tail.int().flip(0).cumprod(0).sum()) if len(image_tail) else 0
                    cut = end - 2 - tail if tail else end
                    run(start, cut)
                    if cut < end:
                        run(cut, end, inputs_embeds[b:b + 1, cut:end].detach(), ignore_4d=True)
                run(0, answer_end)
                cursor = answer_end
                for (block_index, positions) in enumerate(blocks[b]):
                    if positions[0] < cursor:
                        raise ValueError('Latent blocks must follow the assistant marker')
                    run_between(cursor, positions[0])
                    region = regions[b][block_index] if regions is not None else None
                    if self.training:
                        layer = choose_formation_layer([self._life_vlr_raw[i] for i in range(n_layers)], region)
                        target = region
                        limit = int(getattr(self.config, 'life_vlr_region_max_tokens', 128))
                        if limit > 0 and len(target) > limit:
                            slots = torch.linspace(0, len(target) - 1, limit, device=target.device).round().long()
                            target = target[slots]
                        region_basis = visual_basis(target, self.config.life_vlr_region_rank)
                    else:
                        (layer, region_basis) = (int(fixed_layer), None)
                    (image_basis, selected_sources) = self._image_basis(layer, cache, original_positions, original_features)
                    sample_layers.append(layer)
                    sample_sources.append(selected_sources)
                    for pos in positions:
                        raw = self._life_vlr_raw[layer - 1]
                        feedback = norm_preserving_feedback(raw, image_basis, self.config.life_vlr_beta)
                        if region_basis is not None:
                            losses.append(region_ground_loss(raw, region_basis))
                        sample_positions.append(pos)
                        sample_vectors.append(feedback)
                        if self.training:
                            counts[layer] += 1
                        step = run(pos, pos + 1, feedback.detach()[None, None], ignore_4d=True, need_hidden=output_hidden)
                        if output_hidden:
                            sample_hidden.append(step.hidden_states)
                    cursor = positions[-1] + 1
                run_between(cursor, seq_len)
                all_states.append(torch.cat(state_chunks, dim=1))
                caches.append(cache)
                patch_positions.append(sample_positions)
                patch_vectors.append(torch.stack(sample_vectors) if sample_vectors else inputs_embeds.new_empty((0, hidden_size)))
                all_hidden.append(sample_hidden)
                chosen_layers.append(sample_layers)
                source_indices.append(sample_sources)
        finally:
            self._life_vlr_capture = False
            self._life_vlr_raw.clear()
            self._life_vlr_queries.clear()
        ground = torch.stack(losses).mean() if losses else inputs_embeds.sum() * 0.0
        self._life_vlr_pending.update(counts)
        self._life_vlr_diagnostics = dict(life_vlr_ground_loss=ground, life_vlr_formation_counts=dict(counts), life_vlr_formation_layers=chosen_layers, life_vlr_source_positions=source_indices)
        output = Qwen2_5_VLModelOutputWithPast(last_hidden_state=torch.cat(all_states), past_key_values=caches, hidden_states=all_hidden if output_hidden else None, attentions=None, rope_deltas=self.rope_deltas, ce_patch_pos=patch_positions, ce_patch_vec=patch_vectors)
        return output

class MonetLifeVLRForConditionalGeneration(_OriginalCausalLM):

    def __init__(self, config):
        defaults = dict(life_vlr_beta=0.2, life_vlr_top_k=128, life_vlr_region_rank=16, life_vlr_projection_rank=16, life_vlr_region_max_tokens=128, life_vlr_formation_layer_counts={}, life_vlr_formation_layer_mode=None, life_vlr_completed_updates=0, life_vlr_stage_layer_counts={})
        for (name, value) in defaults.items():
            if not hasattr(config, name):
                setattr(config, name, value)
        if not 0 <= config.life_vlr_beta <= 1 or min(config.life_vlr_top_k, config.life_vlr_region_rank, config.life_vlr_projection_rank) <= 0:
            raise ValueError('Invalid LifeVLR projection settings')
        if config.text_config.num_hidden_layers < 2:
            raise ValueError('LifeVLR requires at least two decoder layers')
        config.vocab_size = config.text_config.vocab_size
        config.loss_type = 'ForCausalLMLoss'
        recipe = getattr(config, 'life_vlr_recipe', None) or {}
        if isinstance(recipe, str):
            recipe = {'name': recipe}
        recipe.setdefault('name', 'monet7b_life_vlr_v1')
        config.life_vlr_recipe = recipe
        Qwen2_5_VLPreTrainedModel.__init__(self, config)
        self.model = MonetLifeVLRModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()
        self.visual.requires_grad_(False)

    def pop_life_vlr_formation_counts(self):
        counts = dict(self.model._life_vlr_pending)
        self.model._life_vlr_pending.clear()
        return counts

    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        if kwargs.get('latent_mode', False):
            if not hasattr(output, 'ce_patch_vec'):
                raise ValueError('LifeVLR latent forward requires return_dict=True')
            for (key, value) in self.model._life_vlr_diagnostics.items():
                output[key] = value
            self.model._life_vlr_diagnostics = {}
        return output

    def generate(self, *args, **kwargs):
        raise RuntimeError('Inference requires LIFE-VLR-aware latent generation; standard generation omits visual-subspace feedback')

    @torch.no_grad()
    def generate_life_vlr(self, input_ids, attention_mask=None, max_new_tokens=256, latent_size=8, eos_token_id=None, **kwargs):
        if self.training or input_ids.shape[0] != 1:
            raise ValueError('generate_life_vlr requires model.eval() and a single example')
        if kwargs.pop('do_sample', False) or kwargs.pop('num_beams', 1) != 1:
            raise ValueError('The LifeVLR reference decoder supports greedy generation only')
        ids = input_ids
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask
        eos = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        produced = 0
        while produced < max_new_tokens:
            outputs = self.model(input_ids=ids, attention_mask=mask, latent_mode=True, output_hidden_states=False, return_dict=True, **kwargs)
            token = int(self.lm_head(outputs.last_hidden_state[:, -1]).argmax(-1)[0])
            added = [token]
            if token == self.config.latent_start_id:
                if produced + latent_size + 2 > max_new_tokens:
                    break
                added += [self.config.latent_token_id] * latent_size + [self.config.latent_end_id]
            ids = torch.cat([ids, ids.new_tensor([added])], dim=1)
            mask = torch.cat([mask, mask.new_ones((1, len(added)))], dim=1)
            produced += len(added)
            if token in eos:
                break
        return ids
