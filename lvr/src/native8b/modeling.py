import math
import torch
from transformers import Qwen3VLForConditionalGeneration
from .common import VARIANTS, RECIPE, context_for_step
from .profiles import curriculum
from .engine import training_forward, generate

class LifeVLRMixin:

    def __init__(self, config):
        if getattr(config, 'lvr_head', False) or getattr(config, 'latent_end_token', False):
            raise ValueError('LifeVLR ports require head-free, fixed-step latent generation')
        if getattr(config, 'life_vlr_recipe', RECIPE) != RECIPE:
            raise ValueError('Unsupported LifeVLR checkpoint recipe')
        variant = getattr(config, 'life_vlr_variant', None)
        if variant not in VARIANTS or config.text_config.attention_dropout:
            raise ValueError('Specify a supported LifeVLR variant with zero attention dropout')
        config.lvr_head = config.latent_end_token = False
        config.life_vlr_recipe = RECIPE
        defaults = dict(latent_steps=4, rank=16, top_tokens=128, bbox_max_tokens=128, ground_weight=0.1 if variant in ('h3', 'life_vlr') else 0.0, point_mse_weight=0.1 if variant in ('origin', 'h1') else 0.0, beta=0.2 if variant in ('h3', 'life_vlr') else 0.0, completed_updates=0, candidate_layers=list(range(1, config.text_config.num_hidden_layers)))
        for (name, default) in defaults.items():
            setattr(config, 'life_vlr_' + name, getattr(config, 'life_vlr_' + name, default))
        for name in ('latent_steps', 'rank', 'top_tokens'):
            value = getattr(config, 'life_vlr_' + name)
            if type(value) is not int or value < 1:
                raise ValueError(f'Invalid {name}')
        for name in ('ground_weight', 'point_mse_weight', 'beta'):
            value = getattr(config, 'life_vlr_' + name)
            if not math.isfinite(value) or value < 0 or (name == 'beta' and value > 1):
                raise ValueError(f'Invalid {name}')
        if config.life_vlr_candidate_layers != list(range(1, config.text_config.num_hidden_layers)):
            raise ValueError('Formation candidates are all one-based nonfinal raw block outputs')
        histogram = getattr(config, 'life_vlr_layer_histogram', [0] * len(config.life_vlr_candidate_layers))
        if len(histogram) != len(config.life_vlr_candidate_layers) or any((type(x) is not int or x < 0 for x in histogram)):
            raise ValueError('Invalid global formation histogram')
        modal = 1 + max(range(len(histogram)), key=histogram.__getitem__) if sum(histogram) else None
        inference = getattr(config, 'life_vlr_inference_layer', 1 if variant == 'h1' else modal)
        if variant == 'h1':
            if type(inference) is not int or inference not in config.life_vlr_candidate_layers:
                raise ValueError('H1 retains the original fixed nonfinal inference-layer policy')
        elif inference != modal:
            raise ValueError('Saved formation layer must match the global histogram mode')
        config.life_vlr_layer_histogram = list(histogram)
        config.life_vlr_inference_layer = inference
        config.life_vlr_inference_policy = 'fixed_layer_feedback' if variant == 'h1' else 'global_training_histogram_mode' if variant == 'life_vlr' else 'native_final_RMSNorm'
        config.life_vlr_attention_policy = 'source_full_attention_else_nearest_previous_full_else_first_following_full'
        config.life_vlr_test_uses_bbox = False
        config.life_vlr_readout = 'full_original_image_question_with_saved_latent_inputs'
        schedule = curriculum(variant, getattr(config, 'life_vlr_total_steps', None))
        if getattr(config, 'life_vlr_schedule', schedule) != schedule:
            raise ValueError('Saved curriculum and training horizon disagree')
        config.life_vlr_schedule = schedule
        config.life_vlr_total_steps = sum(schedule.values())
        super().__init__(config)
        config.architectures = [type(self).__name__]
        self._life_vlr_pending_histogram = [0] * len(histogram)
        self._life_vlr_last_layer = None
        self._life_vlr_metrics = {}

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        options = dict(gradient_checkpointing_kwargs or {})
        if options.get('use_reentrant', False):
            raise ValueError('LifeVLR requires non-reentrant checkpointing for formation gradient replay')
        return super().gradient_checkpointing_enable({**options, 'use_reentrant': False})

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, labels=None, pixel_values=None, image_grid_thw=None, roi_token_groups=None, life_vlr_step=None, mm_token_type_ids=None, **kwargs):
        if labels is None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, pixel_values=pixel_values, image_grid_thw=image_grid_thw, mm_token_type_ids=mm_token_type_ids, **kwargs)
        if input_ids is None or any((x is not None for x in (position_ids, past_key_values, inputs_embeds))):
            raise ValueError('Training requires fresh original input IDs, never an old cache/position layout')
        step = self.config.life_vlr_completed_updates if life_vlr_step is None else life_vlr_step
        context = context_for_step(self.config.life_vlr_variant, step, self.config.life_vlr_schedule)
        try:
            return training_forward(self, input_ids, labels, attention_mask, pixel_values, image_grid_thw, roi_token_groups, context)
        finally:
            self.model.rope_deltas = None

    @torch.no_grad()
    def generate(self, inputs=None, **kwargs):
        try:
            return generate(self, kwargs.pop('input_ids', inputs), **kwargs)
        finally:
            self.model.rope_deltas = None

class Qwen3VLWithLifeVLR(LifeVLRMixin, Qwen3VLForConditionalGeneration):
    pass
MODEL_CLASSES = {'qwen3_vl': Qwen3VLWithLifeVLR}
