from functools import lru_cache

@lru_cache(None)
def get_model_class(model_type, variant='origin'):
    if variant not in ('origin', 'life_vlr'):
        raise ValueError('Unsupported MONET variant')
    if model_type == 'qwen2_5_vl':
        if variant == 'origin':
            from backbone.modeling_qwen2_5_vl_monet import Qwen2_5_VLForConditionalGeneration
            return Qwen2_5_VLForConditionalGeneration
        from life_vlr.modeling import MonetLifeVLRForConditionalGeneration
        return MonetLifeVLRForConditionalGeneration
    if model_type == 'qwen3_vl':
        from transformers import Qwen3VLForConditionalGeneration
        from .native8b import NativeMonetMixin
        name = 'MonetQwen3VL' + ('Origin' if variant == 'origin' else 'LifeVLR')
        cls = type(name, (NativeMonetMixin, Qwen3VLForConditionalGeneration),
                   {'monet_variant': variant, '__module__': __name__})
        globals()[name] = cls
        return cls
    raise ValueError('Supported model types: qwen2_5_vl and qwen3_vl')
