import torch

def _flatten_vision_features(vision_outputs):
    pooled = getattr(vision_outputs, 'pooler_output', vision_outputs)
    if isinstance(pooled, torch.Tensor):
        return pooled
    if isinstance(pooled, (tuple, list)):
        return torch.cat(list(pooled), dim=0)
    raise TypeError(f'Unsupported vision output type: {type(vision_outputs)!r}')

def _get_deepstack_features(vision_outputs):
    if hasattr(vision_outputs, 'deepstack_features'):
        return vision_outputs.deepstack_features
    if isinstance(vision_outputs, (tuple, list)) and len(vision_outputs) == 2:
        return vision_outputs[1]
    return None

def _language_model_forward(self, *, input_ids, inputs_embeds, attention_mask, position_ids, past_key_values, cache_position, use_cache, output_attentions, output_hidden_states, visual_pos_masks, deepstack_visual_embeds, model_type, kwargs):
    language_kwargs = dict(kwargs)
    if model_type == 'qwen3_vl':
        language_kwargs.update(visual_pos_masks=visual_pos_masks, deepstack_visual_embeds=deepstack_visual_embeds)
    return self.model.language_model(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask, past_key_values=past_key_values, inputs_embeds=inputs_embeds, cache_position=cache_position, use_cache=use_cache, output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=True, **language_kwargs)
