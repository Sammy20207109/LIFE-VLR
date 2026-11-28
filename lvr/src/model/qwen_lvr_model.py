from transformers import Qwen2_5_VLForConditionalGeneration

class QwenWithLVR(Qwen2_5_VLForConditionalGeneration):

    def __init__(self, config):
        if getattr(config, 'lvr_head', False) or getattr(config, 'latent_end_token', False):
            raise ValueError('Latent training requires lvr_head=False and latent_end_token=False')
        super().__init__(config)
