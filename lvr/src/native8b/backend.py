from contextlib import contextmanager
from dataclasses import dataclass
import torch
from torch.utils.checkpoint import set_checkpoint_early_stop
from .vision_helpers import _flatten_vision_features, _get_deepstack_features
from .vision_helpers import _language_model_forward

@dataclass
class VisionBank:
    features: torch.Tensor
    grid: torch.Tensor
    deepstack: object = None

@torch.no_grad()
def encode_vision(model, pixels, grid):
    result = model.model.get_image_features(pixels, grid, return_dict=True)
    deep = _get_deepstack_features(result) if model.config.model_type == 'qwen3_vl' else None
    return VisionBank(_flatten_vision_features(result).detach(), grid, [x.detach() for x in deep] if deep is not None else None)

def embeddings(model, ids, vision=None):
    emb = model.get_input_embeddings()(ids).clone()
    image = ids.eq(model.config.image_token_id)
    if bool(image.any()):
        if vision is None or int(image.sum()) != len(vision.features):
            raise ValueError('Image placeholders and frozen native vision bank disagree')
        emb = emb.masked_scatter(image.unsqueeze(-1).expand_as(emb), vision.features.to(emb.device, emb.dtype))
    elif vision is not None:
        raise ValueError('A question-only reader cannot receive a visual bank')
    return emb

def positions(model, ids, emb, mask, vision=None):
    model.model.rope_deltas = None
    mm_types = ids.eq(model.config.image_token_id).long()
    pos = model.model.compute_3d_position_ids(input_ids=ids, inputs_embeds=emb, image_grid_thw=vision.grid if vision is not None else None, attention_mask=mask, past_key_values=None, mm_token_type_ids=mm_types)
    text = (mask.long().cumsum(-1) - 1).masked_fill(~mask.bool(), 0)
    if pos is None:
        pos = text[None].expand(3, -1, -1)
    return torch.cat([text[None], pos[-3:]], dim=0)

def decode(model, ids, emb, mask, vision=None, pos=None, cache=None, use_cache=False):
    if pos is None:
        pos = positions(model, ids, emb, mask, vision)
    image = ids.eq(model.config.image_token_id)
    deep = vision.deepstack if vision is not None else None
    cache_position = torch.arange(cache.get_seq_length() if cache is not None else 0, (cache.get_seq_length() if cache is not None else 0) + emb.shape[1], device=emb.device)
    with set_checkpoint_early_stop(False):
        return _language_model_forward(model, input_ids=None, inputs_embeds=emb, attention_mask=mask, position_ids=pos, past_key_values=cache, cache_position=cache_position, use_cache=use_cache, output_attentions=False, output_hidden_states=False, visual_pos_masks=image if deep is not None else None, deepstack_visual_embeds=deep, model_type=model.config.model_type, kwargs={})

def raw_hidden(output):
    return output[0] if isinstance(output, (tuple, list)) else output

@contextmanager
def capture_layer(language, layer, last_only=False):
    captured = {}

    def hook(module, args, output):
        hidden = raw_hidden(output)
        captured['hidden'] = hidden[:, -1].detach().clone() if last_only else hidden
    handle = language.layers[layer - 1].register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()

def full_attention_layers(language):
    return [i + 1 for (i, block) in enumerate(language.layers) if getattr(block, 'self_attn', None) is not None]

def attention_layer(language, source):
    full = full_attention_layers(language)
    if not full:
        raise ValueError('Visual attention steering requires a native full-attention block')
    previous = [n for n in full if n <= source]
    return previous[-1] if previous else full[0]

class PrefillObserver:

    def __init__(self, model, sources, observe_attention):
        (self.model, self.sources) = (model, sources)
        self.observe = sorted({attention_layer(model.model.language_model, n) for n in sources}) if observe_attention else []
        (self.states, self.queries, self.rope, self.handles) = ({}, {}, {}, [])

    def __enter__(self):
        language = self.model.model.language_model
        for number in self.sources:
            self.handles.append(language.layers[number - 1].register_forward_hook(self.state_hook(number)))
        for number in self.observe:
            attention = language.layers[number - 1].self_attn
            self.handles.append(attention.register_forward_pre_hook(self.rope_hook(number), with_kwargs=True))
            self.handles.append(attention.q_norm.register_forward_hook(self.query_hook(number)))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def state_hook(self, number):

        @torch.no_grad()
        def hook(module, args, output):
            self.states[number] = raw_hidden(output)[:, -1].detach().clone()
        return hook

    def rope_hook(self, number):

        @torch.no_grad()
        def hook(module, args, kwargs):
            self.rope[number] = tuple((x[:, -1:].detach().clone() for x in kwargs['position_embeddings']))
        return hook

    def query_hook(self, number):

        @torch.no_grad()
        def hook(module, args, output):
            if output.ndim != 4:
                raise ValueError('Unexpected native q_norm layout')
            self.queries[number] = output[:, -1:].transpose(1, 2).detach().clone()
        return hook

    @torch.no_grad()
    def probabilities(self, source, cache, mask):
        number = attention_layer(self.model.model.language_model, source)
        attention = self.model.model.language_model.layers[number - 1].self_attn
        if self.model.config.model_type == 'qwen3_vl':
            from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        query = self.queries[number]
        query = apply_rotary_pos_emb(query, query, *self.rope[number])[0]
        if hasattr(cache, 'layers'):
            keys = cache.layers[number - 1].keys
        elif hasattr(cache, 'key_cache'):
            keys = cache.key_cache[number - 1]
        else:
            keys = cache[number - 1][0]
        if keys is None or keys.shape[-2] != mask.shape[1]:
            raise ValueError('Native full-attention keys and padding mask disagree')
        with torch.autocast(device_type=query.device.type, enabled=False):
            heads = query.shape[1]
            groups = heads // keys.shape[1]
            q = query.float().reshape(len(query), keys.shape[1], groups, 1, attention.head_dim)
            scores = torch.einsum('bkgtd,bksd->bkgts', q, keys.float()).reshape(len(query), heads, -1)
            probabilities = (scores * attention.scaling).masked_fill(~mask[:, None].bool(), -float('inf')).softmax(-1).mean(1)
        return (probabilities.detach(), number)
