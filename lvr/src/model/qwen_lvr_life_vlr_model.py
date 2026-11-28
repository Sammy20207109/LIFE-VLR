from collections import OrderedDict
import math
import torch
from src.model.qwen_lvr_model import QwenWithLVR
from src.model.qwen_lvr_cached_rollout_model import _preserve_flash_attention_mask
from src.train.monkey_patch_forward_lvr import qwen2_5_mixed_modality_forward_lvr_inference
from src.train.forward_lvr_life_vlr import RECIPE, CONTEXTS, GENERIC_QUESTION, training_forward, generate_combo

class QwenWithLifeVLR(QwenWithLVR):

    def __init__(self, config):
        if getattr(config, 'lvr_head', False) or getattr(config, 'latent_end_token', False) or config.text_config.attention_dropout:
            raise ValueError('LIFE-VLR requires zero attention dropout and no additional head or adapter')
        config.lvr_head = config.latent_end_token = False
        if getattr(config, 'life_vlr_recipe', RECIPE) != RECIPE:
            raise ValueError('Unsupported LIFE-VLR checkpoint recipe')
        defaults = dict(latent_steps=4, rank=16, top_tokens=128, bbox_max_tokens=128, ground_weight=0.1, beta=0.2)
        for (name, default) in defaults.items():
            setattr(config, 'life_vlr_' + name, getattr(config, 'life_vlr_' + name, default))
        for name in ('latent_steps', 'rank', 'top_tokens'):
            value = getattr(config, 'life_vlr_' + name)
            if type(value) is not int or value < (2 if name == 'latent_steps' else 1):
                raise ValueError(f'Invalid LIFE-VLR {name}')
        if type(config.life_vlr_bbox_max_tokens) is not int or config.life_vlr_bbox_max_tokens < 0:
            raise ValueError('bbox_max_tokens is nonnegative; 0 means all ROI tokens')
        if not math.isfinite(config.life_vlr_beta) or not 0 <= config.life_vlr_beta <= 1 or (not math.isfinite(config.life_vlr_ground_weight)) or (config.life_vlr_ground_weight < 0):
            raise ValueError('Invalid LIFE-VLR grounding/projection strength')
        candidates = list(range(1, config.text_config.num_hidden_layers))
        if getattr(config, 'life_vlr_candidate_layers', candidates) != candidates:
            raise ValueError('Use one-based nonfinal decoder outputs as formation candidates')
        histogram = getattr(config, 'life_vlr_layer_histogram', [0] * len(candidates))
        if len(histogram) != len(candidates) or any((type(value) is not int or value < 0 for value in histogram)):
            raise ValueError('Invalid saved global formation-layer histogram')
        mode = candidates[max(range(len(candidates)), key=histogram.__getitem__)] if sum(histogram) else None
        if getattr(config, 'life_vlr_inference_layer', mode) != mode:
            raise ValueError('Saved inference layer must be the mode of the global training histogram')
        super().__init__(config)
        config.architectures = ['QwenWithLifeVLR']
        config.life_vlr_recipe = RECIPE
        config.life_vlr_candidate_layers = candidates
        config.life_vlr_layer_histogram = list(histogram)
        config.life_vlr_inference_layer = mode
        config.life_vlr_completed_updates = getattr(config, 'life_vlr_completed_updates', 0)
        config.life_vlr_train_selection = 'argmax_mean_z1_cosine_to_bbox_token_mean_per_rank_microbatch'
        config.life_vlr_inference_policy = 'global_training_histogram_mode_fixed_for_all_samples_and_latents'
        config.life_vlr_indexing = 'one_based_nonfinal_decoder_output_before_final_RMSNorm'
        config.life_vlr_feedback = 'formation_layer_z1_attention_subspace_fixed_per_sample_norm_preserving'
        config.life_vlr_supervision = 'bbox'
        config.life_vlr_test_uses_bbox = False
        config.life_vlr_grounding_all_stages = True
        config.life_vlr_objective = 'answer_ce_plus_raw_prediction_normalized_off_subspace_energy'
        config.life_vlr_readout = 'full_image_question_projected_latent_inputs_lvr_end_answer'
        config.life_vlr_schedule = {'full': 1000, 'question_latent': 2000, 'image_latent': 2000}
        config.life_vlr_generic_question = GENERIC_QUESTION
        config.life_vlr_gradient_policy = 'cached_detached_rollout_full_context_formation_gradient_replay_plus_context_reader_CE'
        self.life_vlr_eval_context = 'full'
        self._last_life_vlr_layer = None
        self._last_life_vlr_step_energy = None
        self._last_life_vlr_diagnostics = {}
        self._life_vlr_mask_guard = self.model.language_model.register_forward_pre_hook(_preserve_flash_attention_mask, with_kwargs=True)

    def load_state_dict(self, state_dict, strict=True, assign=False):

        def current(name):
            if name == 'visual' or name.startswith('visual.'):
                return 'model.' + name
            if name == 'model' or (name.startswith('model.') and (not name.startswith(('model.language_model.', 'model.visual.'))) and (name not in ('model.language_model', 'model.visual'))):
                return 'model.language_model' + name[len('model'):]
            return name
        converted = OrderedDict()
        for (name, value) in state_dict.items():
            key = current(name)
            if key in converted:
                raise ValueError(f'Ambiguous saved parameter: {key}')
            converted[key] = value
        if hasattr(state_dict, '_metadata'):
            legacy = any((name.startswith('visual.') or name.startswith('model.layers.') for name in state_dict))
            converted._metadata = {current(name) if legacy else name: value for (name, value) in state_dict._metadata.items()}
        return super().load_state_dict(converted, strict=strict, assign=assign)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        options = dict(gradient_checkpointing_kwargs or {})
        if options.get('use_reentrant', False):
            raise ValueError('LIFE-VLR requires non-reentrant gradient checkpointing')
        return super().gradient_checkpointing_enable({**options, 'use_reentrant': False})

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, pixel_values=None, pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None, rope_deltas=None, cache_position=None, second_per_grid_ts=None, lvr_tokens=None, lvr_tokens_thw=None, lvr_mode_switch=None, last_position_hidden_state=None, roi_token_groups=None, combo_readout_context=None, **kwargs):
        if labels is not None:
            if input_ids is None or any((value is not None for value in (inputs_embeds, past_key_values, position_ids, pixel_values_videos, video_grid_thw, lvr_mode_switch))) or return_dict is False or (combo_readout_context is None):
                raise ValueError('Trainer must provide fresh training data and the optimizer-step curriculum context')
            try:
                return training_forward(self, input_ids, labels, attention_mask, pixel_values, image_grid_thw, roi_token_groups, combo_readout_context)
            finally:
                self.model.rope_deltas = None
        return qwen2_5_mixed_modality_forward_lvr_inference(self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=None, use_cache=use_cache, output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=return_dict, pixel_values=pixel_values, pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, rope_deltas=rope_deltas, cache_position=cache_position, second_per_grid_ts=second_per_grid_ts, lvr_mode_switch=lvr_mode_switch, last_position_hidden_state=last_position_hidden_state, **kwargs)

    @torch.no_grad()
    def generate(self, inputs=None, readout_context=None, **kwargs):
        context = readout_context or self.life_vlr_eval_context
        if context not in CONTEXTS or kwargs.get('decoding_strategy', 'steps') != 'steps':
            raise ValueError('Use a known readout context and fixed-step latent generation')
        steps = kwargs.get('lvr_steps')
        if steps is not None and list(steps) != [self.config.life_vlr_latent_steps]:
            raise ValueError('Use the saved training latent count')
        try:
            return generate_combo(self, kwargs.pop('input_ids', inputs), context, **kwargs)
        finally:
            self.model.rope_deltas = None
