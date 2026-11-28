def _preserve_flash_attention_mask(language, args, kwargs):
    mask = kwargs.get('attention_mask')
    if language.config._attn_implementation != 'flash_attention_2' or mask is None or isinstance(mask, dict) or (mask.ndim != 2):
        return
    masks = {'full_attention': mask}
    if language.has_sliding_layers:
        masks['sliding_attention'] = mask
    return (args, {**kwargs, 'attention_mask': masks})
