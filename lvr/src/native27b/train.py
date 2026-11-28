from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional
import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoProcessor, HfArgumentParser, Trainer, TrainerCallback, TrainingArguments as HFTrainingArguments, set_seed
from .data import make_native27b_data_module
from .geometry import configure_generic
from .registry import MODEL_CLASSES
from .protocol import PROFILES, horizon, check_checkpoint
from .collator import ManifoldDataCollator
from .trainer import Qwen35LifeVLRTrainer

@dataclass
class MethodArguments:
    profile: str = 'base_27b'
    variant: str = 'h1'
    model_id: str = ''
    subspace_rank: int = 16
    top_image_tokens: int = 128
    bbox_max_tokens: int = 128
    ground_weight: float = 0.1
    feedback_beta: float = 0.2
    latent_steps: int = 4
    h1_inference_layer: int = 1
    formation_layer: int = 3
    attn_implementation: str = 'sdpa'

@dataclass
class DataArguments:
    data_path: str = ''
    image_folder: str = ''
    image_min_pixels: int = 131072
    image_max_pixels: int = 5242880
    image_resized_width: Optional[int] = None
    image_resized_height: Optional[int] = None
    random_seed: int = 42

@dataclass
class TrainingArguments(HFTrainingArguments):
    use_liger_kernel: bool = True
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    origin_packing: bool = False
    enable_data_packing: bool = True
    max_packed_tokens: int = 16384
    max_instance_per_batch: int = 1
    long_seq_threshold: int = 4096
    remove_unused_columns: bool = False
    report_to: list[str] = field(default_factory=list)

class ProtocolCallback(TrainerCallback):

    def __init__(self, model):
        self.model = model

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step != self.model.config.life_vlr_completed_updates:
            raise ValueError('Resume optimizer step and saved curriculum/histogram do not agree')

    def on_step_end(self, args, state, control, **kwargs):
        (model, cfg) = (self.model, self.model.config)
        if cfg.life_vlr_variant in ('h1', 'life_vlr'):
            counts = torch.tensor(model._life_vlr_pending_histogram, dtype=torch.long, device=args.device)
            if dist.is_initialized():
                dist.all_reduce(counts)
            cfg.life_vlr_layer_histogram = [a + b for (a, b) in zip(cfg.life_vlr_layer_histogram, counts.cpu().tolist())]
            if cfg.life_vlr_variant == 'life_vlr':
                fixed = getattr(cfg, 'life_vlr_formation_layer', None)
                cfg.life_vlr_inference_layer = fixed if fixed is not None else 1 + max(range(len(counts)), key=cfg.life_vlr_layer_histogram.__getitem__)
            model._life_vlr_pending_histogram = [0] * len(counts)
        rows = torch.tensor(model._life_vlr_pending_sample_rows, dtype=torch.long, device=args.device)
        if dist.is_initialized():
            dist.all_reduce(rows)
        cfg.life_vlr_sample_uses_global = getattr(cfg, 'life_vlr_sample_uses_global', 0) + int(rows)
        model._life_vlr_pending_sample_rows = 0
        cfg.life_vlr_completed_updates = state.global_step

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs['life_vlr/sample_uses_global'] = getattr(self.model.config, 'life_vlr_sample_uses_global', 0)
            logs.update({'life_vlr/' + key: value for (key, value) in self.model._life_vlr_metrics.items() if isinstance(value, (int, float))})

    def on_save(self, args, state, control, **kwargs):
        if args.should_save:
            save_layer_counts(self.model, Path(args.output_dir) / f'checkpoint-{state.global_step}')

def save_layer_counts(model, destination):
    cfg = model.config
    if cfg.life_vlr_variant not in ('h1', 'life_vlr'):
        return
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    report = dict(candidate_layers=cfg.life_vlr_candidate_layers, global_histogram=cfg.life_vlr_layer_histogram, fixed_formation_layer=getattr(cfg, 'life_vlr_formation_layer', None), inference_layer=cfg.life_vlr_inference_layer, inference_policy=cfg.life_vlr_inference_policy, completed_updates=cfg.life_vlr_completed_updates, count_unit='teacher prediction slots' if cfg.life_vlr_variant == 'h1' else 'batch_rows * latent_steps per selection')
    (destination / 'FORMATION_LAYER_COUNTS.json').write_text(json.dumps(report, indent=2) + '\n')

def train(expected_variant=None):
    (method, data, args) = HfArgumentParser((MethodArguments, DataArguments, TrainingArguments)).parse_args_into_dataclasses()
    if expected_variant is not None and method.variant != expected_variant:
        raise ValueError('Use the dedicated entry for the requested method')
    if method.profile not in PROFILES:
        raise ValueError('Unknown model profile')
    total = args.max_steps
    if total < 1:
        raise ValueError('Set a positive max_steps in this Qwen3.5 method script')
    if args.max_steps != total or not args.enable_data_packing or args.max_instance_per_batch < 1 or args.remove_unused_columns or (not args.gradient_checkpointing):
        raise ValueError(f'Use {total} steps, valid original packing, original Qwen3.5 reentrant checkpointing, keep all columns')
    requested_batch_size = args.per_device_train_batch_size
    if args.origin_packing:
        args.per_device_train_batch_size = 1
    effective_batch_max = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size * (args.max_instance_per_batch if args.origin_packing else 1)
    effective_batch = None if args.origin_packing else effective_batch_max
    if method.latent_steps != 4 or not args.bf16 or args.fp16:
        raise ValueError('Production LifeVLR protocol uses bf16 and exactly four online latent states')
    args.gradient_checkpointing_kwargs = {'use_reentrant': True}
    set_seed(args.seed)
    initial = Path(args.resume_from_checkpoint or method.model_id).resolve()
    if args.resume_from_checkpoint:
        (saved, _) = check_checkpoint(initial, method.profile, 'trained', method.variant)
        if sum(saved['life_vlr_schedule'].values()) != total:
            raise ValueError('Resume must preserve its original curriculum; use a fresh output for the 2500-step trial')
        trainer_state = json.loads((initial / 'trainer_state.json').read_text())
        if trainer_state['global_step'] != saved['life_vlr_completed_updates']:
            raise ValueError('Resume checkpoint is missing matching trainer state')
        expected = dict(life_vlr_rank=method.subspace_rank, life_vlr_top_tokens=method.top_image_tokens, life_vlr_bbox_max_tokens=method.bbox_max_tokens, life_vlr_latent_steps=method.latent_steps, life_vlr_ground_weight=method.ground_weight if method.variant in ('h3', 'life_vlr') else 0.0, life_vlr_beta=method.feedback_beta if method.variant in ('h3', 'life_vlr') else 0.0)
        if any((saved.get(key) != value for (key, value) in expected.items())):
            raise ValueError('Resume cannot change the trained method hyperparameters')
        if method.variant == 'h1' and saved['life_vlr_inference_layer'] != method.h1_inference_layer:
            raise ValueError("Resume must preserve H1's saved fixed inference layer")
        if method.variant == 'life_vlr' and saved.get('life_vlr_formation_layer', method.formation_layer) != method.formation_layer:
            raise ValueError("Resume must preserve Enhanced's saved fixed formation layer")
    else:
        kind = 'origin' if method.variant in ('h2', 'h3') else 'base'
        (saved, _) = check_checkpoint(initial, method.profile, kind)
        output = Path(args.output_dir)
        if (output / 'config.json').exists() or any(output.glob('checkpoint-*')):
            raise ValueError('Output already contains weights; set RESUME_FROM_CHECKPOINT explicitly or choose a new output')
    config = AutoConfig.from_pretrained(initial, local_files_only=True)
    if not args.resume_from_checkpoint:
        for key in list(config.to_dict()):
            if key.startswith('life_vlr_'):
                delattr(config, key)
        config.life_vlr_variant = method.variant
        config.life_vlr_total_steps = total
        (config.life_vlr_rank, config.life_vlr_top_tokens) = (method.subspace_rank, method.top_image_tokens)
        config.life_vlr_bbox_max_tokens = method.bbox_max_tokens
        config.life_vlr_latent_steps = method.latent_steps
        config.life_vlr_ground_weight = method.ground_weight if method.variant in ('h3', 'life_vlr') else 0.0
        config.life_vlr_beta = method.feedback_beta if method.variant in ('h3', 'life_vlr') else 0.0
        config.life_vlr_point_mse_weight = 0.1 if method.variant in ('origin', 'h1') else 0.0
        config.life_vlr_init_checkpoint = str(initial)
        state_file = initial / 'trainer_state.json'
        config.life_vlr_origin_steps = json.loads(state_file.read_text()).get('global_step') if state_file.exists() else None
        config.life_vlr_profile = method.profile
        if method.variant == 'h1':
            config.life_vlr_inference_layer = method.h1_inference_layer
    if method.variant == 'life_vlr':
        config.life_vlr_formation_layer = method.formation_layer
        config.life_vlr_inference_layer = method.formation_layer
        config.life_vlr_inference_policy = 'fixed_layer_feedback'
    config.use_cache = False
    (model, loading) = MODEL_CLASSES[method.variant].from_pretrained(initial, config=config, dtype=torch.bfloat16, attn_implementation=method.attn_implementation, local_files_only=True, output_loading_info=True)
    config = model.config
    issues = {key: loading[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if loading.get(key)}
    if issues:
        raise ValueError(f'Parameter-compatible initialization failed: {issues}')
    for parameter in model.model.visual.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.language_model.parameters():
        parameter.requires_grad_(True)
    for parameter in model.lm_head.parameters():
        parameter.requires_grad_(True)
    processor = AutoProcessor.from_pretrained(initial, local_files_only=True)
    tokens = (('<|lvr_start|>', 'lvr_start_id'), ('<|lvr|>', 'lvr_id'), ('<|lvr_latent_end|>', 'lvr_latent_end_id'), ('<|lvr_end|>', 'lvr_end_id'))
    for (token, key) in tokens:
        processor.tokenizer.add_tokens(token, special_tokens=True)
        number = processor.tokenizer.convert_tokens_to_ids(token)
        if getattr(model.config, key, number) != number:
            raise ValueError(f'Origin/resume tokenizer lost the trained token ID: {token}')
        setattr(model.config, key, number)
    if model.get_input_embeddings().num_embeddings < len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))
    model.config.life_vlr_im_start_id = processor.tokenizer.convert_tokens_to_ids('<|im_start|>')
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    configure_generic(model.config, processor)
    model.enable_input_require_grads()
    (module, _) = make_native27b_data_module(processor=processor, data_args=data, training_args=args, model_type=config.model_type, packed=True)
    module['data_collator'] = ManifoldDataCollator(module['data_collator'], config.lvr_start_id, config.lvr_id)
    trainer = Qwen35LifeVLRTrainer(model=model, processing_class=processor, args=args, callbacks=[ProtocolCallback(model)], **module)
    if args.should_save:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        manifest = dict(profile=method.profile, variant=method.variant, initialization=str(initial), additional_optimizer_steps=total, effective_batch=effective_batch, nominal_sample_uses=None if args.origin_packing else total * effective_batch, effective_batch_max=effective_batch_max, sample_uses_upper_bound=total * effective_batch_max, requested_per_device_train_batch_size=requested_batch_size, packed_items_per_device=args.per_device_train_batch_size, max_instance_per_batch=args.max_instance_per_batch, origin_packing=args.origin_packing, per_device_train_batch_size=args.per_device_train_batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps, world_size=args.world_size, curriculum=config.life_vlr_schedule, implementation='src/native27b', formation_layer=getattr(config, 'life_vlr_formation_layer', None), inference_policy=config.life_vlr_inference_policy, native_cache='Qwen3_5DynamicCache: KV + conv + recurrent', training_backend='qwen35_native_liger_reentrant', deepspeed_config=args.deepspeed, frozen_vision=True, latent_steps=4, origin_continuation=method.variant in ('h2', 'h3'), image_patch_size=16, image_min_pixels=data.image_min_pixels, image_max_pixels=data.image_max_pixels, origin_steps=config.life_vlr_origin_steps, native_attention_implementation=method.attn_implementation)
        (Path(args.output_dir) / 'life_vlr_training.json').write_text(json.dumps(manifest, indent=2) + '\n')
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()
    if args.should_save:
        report = Path(args.output_dir) / 'life_vlr_training.json'
        recorded = json.loads(report.read_text())
        recorded['actual_sample_uses_global'] = getattr(model.config, 'life_vlr_sample_uses_global', 0)
        report.write_text(json.dumps(recorded, indent=2) + '\n')
    model.config.use_cache = True
    trainer.save_model(args.output_dir)
    if args.should_save:
        processor.save_pretrained(args.output_dir)
        save_layer_counts(model, args.output_dir)
if __name__ == '__main__':
    train()
