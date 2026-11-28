import argparse
import json
import logging
import os
from pathlib import Path
from .profiles import PROFILES, validate_config

def arguments(argv=None, cache=False):
    p = argparse.ArgumentParser(description='Train a MONet stage or configure teacher-target extraction.')
    p.add_argument('--profile', choices=tuple(PROFILES), required=True)
    p.add_argument('--variant', choices=('origin', 'life_vlr'), required=True)
    p.add_argument('--stage', choices=('sft_stage1', 'sft_stage2', 'sft_stage3'), default='sft_stage1')
    for name in ('load_model_path', 'save_model_path', 'dataset_root'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--data_path', nargs='+', required=True)
    for name in ('deepspeed', 'teacher_reps_dir', 'teacher_latent_dir', 'log_file'):
        p.add_argument('--' + name)
    for (name, default) in dict(seed=42, warmup_steps=10, bsz=1, grad_accum_steps=16, max_steps=1000, epochs=2, latent_size=8, save_freq=250, log_freq=10, memory_cleanup_steps=0, sft_stage1_global_img_tokens=2000, sft_stage1_per_img_tokens=1280, sft_stage2_global_img_tokens=1500, sft_stage2_per_img_tokens=1280, sft_stage3_img_tokens=2000, life_vlr_rank=16, life_vlr_top_tokens=128, life_vlr_region_max_tokens=128).items():
        p.add_argument('--' + name, type=int, default=default)
    for (name, default) in dict(weight_decay=0.01, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, max_grad_norm=1.0, lr=1e-05, alignment_weight=2.0, ce_emphasize_factor=4.0, emphasize_latent_weight=2.0, life_vlr_beta=0.2, life_vlr_ground_weight=0.1).items():
        p.add_argument('--' + name, type=float, default=default)
    p.add_argument('--lr_scheduler_type', choices=('linear',), default='linear')
    p.add_argument('--alignment_layer', choices=('all_layers',), default='all_layers')
    p.add_argument('--attn_implementation', choices=('sdpa', 'eager'), default='sdpa')
    p.add_argument('--image_resize', choices=('global', 'clear_question_img'), default='global')
    for name in ('disable_gradient_checkpointing', 'shuffle_train', 'resume_from_checkpoint', 'resume'):
        p.add_argument('--' + name, action='store_true')
    if cache:
        p.add_argument('--kind', choices=('observations', 'latents'), required=True)
    a = p.parse_args(argv)
    if any((getattr(a, key) < 1 for key in ('bsz', 'grad_accum_steps', 'latent_size', 'save_freq', 'log_freq', 'life_vlr_rank', 'life_vlr_top_tokens', 'life_vlr_region_max_tokens'))):
        p.error('Batch, accumulation, latent size, image rank and intervals must be positive')
    if a.memory_cleanup_steps < 0 or not 0 <= a.life_vlr_beta <= 1 or (not 0 <= a.life_vlr_ground_weight < float('inf')):
        p.error('Invalid memory cleanup / LifeVLR strength')
    if cache:
        if a.bsz != 1:
            p.error('Teacher cache uses batch size 1')
        a.stage = 'sft_stage1' if a.kind == 'observations' else 'sft_stage2'
        if a.kind == 'observations' and a.variant != 'origin':
            p.error('Observation targets must be extracted from the baseline Stage1 model')
    elif a.stage != 'sft_stage1' and a.max_steps != (500 if a.profile == 'base_27b' else 1000):
        p.error('Use the configured backbone training duration: 500 updates for 27B, 1000 for 3B/8B')
    elif a.stage == 'sft_stage1' and a.variant != 'origin':
        p.error('Stage1 uses the MONet baseline objective')
    (source, destination) = (Path(a.load_model_path).resolve(), Path(a.save_model_path).resolve())
    if source == destination or source in destination.parents or destination in source.parents:
        p.error('Output must be separate from source checkpoint')
    if a.stage != 'sft_stage1' and a.deepspeed and json.loads(Path(a.deepspeed).read_text()).get('zero_optimization', {}).get('stage') == 3:
        p.error('This MONET dynamic latent implementation uses ZeRO-2; ZeRO-3 variable module traversal is not supported')
    return a

def configure(config, a, processor, restore=False):
    from .data import prepare_processor
    validate_config(config.to_dict(), a.profile)
    marker = dict(name='training_v1', profile=a.profile, variant=a.variant, latent_size=a.latent_size, alignment_layer='all_layers', stage1_epochs=1 if a.profile == 'base_27b' else 4, stage2_steps=500 if a.profile == 'base_27b' else 1000, stage3_steps=500 if a.profile == 'base_27b' else 1000, gradient_policy='origin_detached_previous_latent_inputs', mask_policy='helper_pruned_readout' if config.model_type == 'qwen3_5' else 'monet_4d_helper_mask')
    if a.variant == 'life_vlr':
        marker.update(rank=a.life_vlr_rank, top_tokens=a.life_vlr_top_tokens, beta=a.life_vlr_beta, ground_weight=a.life_vlr_ground_weight, region_max_tokens=a.life_vlr_region_max_tokens, stage3_curriculum=[100, 200, 200] if a.profile == 'base_27b' else [200, 400, 400])
    if restore and (getattr(config, 'training_recipe', None) != marker or config.stage != a.stage):
        raise ValueError('Resume checkpoint profile, branch, stage or MONET recipe mismatch')
    prepare_processor(processor, config, add_tokens=a.stage == 'sft_stage1' and (not restore))
    config.stage = a.stage
    config.use_cache = False
    config.loss_type = 'ForCausalLMLoss'
    config.training_profile = a.profile
    config.training_variant = a.variant
    config.training_recipe = marker
    config.life_vlr_region_rank = config.life_vlr_projection_rank = a.life_vlr_rank
    config.life_vlr_top_k = a.life_vlr_top_tokens
    config.life_vlr_beta = a.life_vlr_beta
    config.life_vlr_ground_weight = a.life_vlr_ground_weight
    config.life_vlr_region_max_tokens = a.life_vlr_region_max_tokens
    if a.variant == 'life_vlr' and (not restore):
        config.life_vlr_formation_layer_counts = {}
        config.life_vlr_stage_layer_counts = {}
        config.life_vlr_formation_layer_mode = None
        config.life_vlr_completed_updates = 0
    return config

def load_model(a, source, config, processor):
    import torch
    from .modeling import get_model_class
    cls = get_model_class(config.model_type, a.variant)
    (model, info) = cls.from_pretrained(source, config=config, torch_dtype=torch.bfloat16, attn_implementation=a.attn_implementation, local_files_only=True, output_loading_info=True)
    if any((info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))):
        raise ValueError(f'Checkpoint incompatible with native MONET adapter: {info}')
    if a.stage == 'sft_stage1':
        model.resize_token_embeddings(len(processor.tokenizer))
    elif model.get_input_embeddings().num_embeddings < len(processor.tokenizer):
        raise ValueError('Stage1 embeddings do not cover the MONET tokenizer')
    config.vocab_size = len(processor.tokenizer)
    vision = getattr(model, 'visual', None)
    if vision is None:
        vision = getattr(model.model, 'visual', None)
    if vision is None:
        raise ValueError('Native model has no vision encoder')
    for parameter in vision.parameters():
        parameter.requires_grad_(False)
    return model

def main(argv=None):
    a = arguments(argv)
    import torch
    from transformers import AutoConfig, AutoProcessor, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from .data import MonetCollator, load_training_data
    from .trainer import MonetTrainer
    from .cache import data_identity
    set_seed(a.seed)
    destination = Path(a.save_model_path)
    resume = get_last_checkpoint(str(destination)) if destination.is_dir() and a.resume_from_checkpoint else None
    if a.resume_from_checkpoint and (not resume):
        raise ValueError('Checkpoint resume requested, but no checkpoint exists')
    source = resume or a.load_model_path
    rank = int(os.environ.get('RANK', '0'))
    handlers = [logging.StreamHandler()]
    if rank == 0 and a.log_file:
        Path(a.log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(a.log_file, mode='a'))
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    processor = AutoProcessor.from_pretrained(source, use_fast=True, local_files_only=True)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    if not resume and a.stage != 'sft_stage1':
        if getattr(config, 'training_profile', None) != a.profile or getattr(config, 'stage', None) != 'sft_stage1' or getattr(config, 'training_variant', None) != 'origin':
            raise ValueError('Each Stage2/Stage3 must initialize from this profile shared Stage1')
    configure(config, a, processor, restore=bool(resume))
    if resume and a.variant == 'life_vlr':
        step = json.loads((Path(resume) / 'trainer_state.json').read_text())['global_step']
        if step != getattr(config, 'life_vlr_completed_updates', None):
            raise ValueError('The resumed optimizer step must match the saved formation-layer histogram step')
    cache_signature = None
    if a.stage != 'sft_stage1':
        directory = a.teacher_reps_dir if a.stage == 'sft_stage2' else a.teacher_latent_dir
        if not directory:
            raise ValueError('Missing teacher cache directory')
        marker = json.loads((Path(directory) / 'cache_manifest.json').read_text())
        kind = 'observations' if a.stage == 'sft_stage2' else 'latents'
        variant = 'origin' if kind == 'observations' else a.variant
        if not marker.get('complete') or marker.get('profile') != a.profile or marker.get('variant') != variant or (marker.get('kind') != kind) or (marker.get('data') != data_identity(a)) or (not marker.get('signature')):
            raise ValueError('Teacher cache is incomplete or belongs to another profile/branch/data')
        cache_signature = marker['signature']
    distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
    training = TrainingArguments(output_dir=a.save_model_path, max_steps=a.max_steps, num_train_epochs=a.epochs, per_device_train_batch_size=a.bsz, gradient_accumulation_steps=a.grad_accum_steps, learning_rate=a.lr, warmup_steps=a.warmup_steps, lr_scheduler_type=a.lr_scheduler_type, weight_decay=a.weight_decay, adam_beta1=a.adam_beta1, adam_beta2=a.adam_beta2, adam_epsilon=a.adam_epsilon, max_grad_norm=a.max_grad_norm, logging_steps=a.log_freq, save_strategy='steps', save_steps=a.save_freq, save_total_limit=10, optim='adamw_torch_fused', bf16=True, remove_unused_columns=False, gradient_checkpointing=not a.disable_gradient_checkpointing, gradient_checkpointing_kwargs={'use_reentrant': False}, report_to=[], ddp_find_unused_parameters=False if distributed else None, dataloader_num_workers=4 if distributed else 0, dataloader_pin_memory=True, deepspeed=a.deepspeed or None, save_on_each_node=False, seed=a.seed, data_seed=a.seed)
    for name in ('stage', 'variant', 'alignment_layer', 'alignment_weight', 'latent_size', 'emphasize_latent_weight', 'teacher_reps_dir', 'teacher_latent_dir', 'ce_emphasize_factor', 'memory_cleanup_steps', 'life_vlr_ground_weight'):
        setattr(training, name, getattr(a, name))
    training.teacher_cache_signature = cache_signature
    model = load_model(a, source, config, processor)
    if training.gradient_checkpointing:
        model.enable_input_require_grads()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rows = load_training_data(a)
    trainer = MonetTrainer(model=model, args=training, train_dataset=rows, data_collator=MonetCollator(processor, a), processing_class=processor)
    logging.info('MONET %s %s %s: %d samples, batch %d, accumulation %d', a.profile, a.variant, a.stage, len(rows), a.bsz, a.grad_accum_steps)
    trainer.train(resume_from_checkpoint=resume)
    model.config.monet_completed_updates = int(trainer.state.global_step)
    trainer.save_model(a.save_model_path)
    if trainer.is_world_process_zero():
        processor.save_pretrained(a.save_model_path)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
if __name__ == '__main__':
    main()
