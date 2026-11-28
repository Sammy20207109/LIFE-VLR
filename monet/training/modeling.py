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
    if model_type in ('qwen3_vl', 'qwen3_5'):
        if model_type == 'qwen3_vl':
            from transformers import Qwen3VLForConditionalGeneration as BaseModel
        else:
            from transformers import Qwen3_5ForConditionalGeneration as BaseModel
        from .native8b import NativeMonetMixin
        name = ('MonetQwen3VL' if model_type == 'qwen3_vl' else 'MonetQwen35') + ('Origin' if variant == 'origin' else 'LifeVLR')
        cls = type(name, (NativeMonetMixin, BaseModel),
                   {'monet_variant': variant, '__module__': __name__})
        globals()[name] = cls
        return cls
    raise ValueError('Supported model types: qwen2_5_vl, qwen3_vl, and qwen3_5')
