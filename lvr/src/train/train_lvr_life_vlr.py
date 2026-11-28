import json
from pathlib import Path
import torch
from transformers import AutoConfig, AutoProcessor, HfArgumentParser, set_seed
from src.params_life_vlr import ModelArguments, DataArguments, TrainingArguments
from src.model.qwen_lvr_life_vlr_model import QwenWithLifeVLR
from src.train.forward_lvr_life_vlr import RECIPE, SETTING_NAMES, configure_generic
from src.trainer.lvr_life_vlr_trainer import QwenLifeVLRTrainer, save_layer_statistics
from src.dataset import make_packed_supervised_data_module_lvr
from src.dataset.lvr_manifold_collator import ManifoldDataCollator
from src.train.monkey_patch_dataloader import replace_train_dataloader
from src.train.monkey_patch_patch_emb import replace_qwen_2_5_vl_patch_emb
from src.train.train_utils import safe_save_model_for_hf_trainer
TOKENS = (('<|lvr_start|>', 'lvr_start_id'), ('<|lvr|>', 'lvr_id'), ('<|lvr_latent_end|>', 'lvr_latent_end_id'), ('<|lvr_end|>', 'lvr_end_id'))

def train():
    (model_args, data_args, args) = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments)).parse_args_into_dataclasses()
    if args.max_steps != 5000 or args.loss_lvr_lambda != 0 or args.mode_switch_loss or args.label_smoothing_factor:
        raise ValueError('LVR + LIFE-VLR requires 5000 optimizer updates and the answer-CE plus grounding objective')
    if args.online_checkpoint or args.lora_enable or args.bits != 16 or args.checkpoint_name or (not model_args.coconut) or model_args.lvr_head or model_args.latent_end_token or args.freeze_llm or (not args.freeze_vision_tower) or (not args.freeze_merger):
        raise ValueError('Train the language backbone and LM head; freeze the vision encoder and merger; disable additional adapters and heads')
    if not args.enable_data_packing or args.max_instance_per_batch != 1 or model_args.max_lvr_tokens is not None:
        raise ValueError('Use one independent image/question per packed item')
    effective_batch = args.world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps
    if effective_batch != 32:
        raise ValueError(f'Keep effective batch32; got {effective_batch}')
    if args.deepspeed:
        ds = args.deepspeed if isinstance(args.deepspeed, dict) else json.loads(Path(args.deepspeed).read_text())
        if ds.get('zero_optimization', {}).get('stage') != 2:
            raise ValueError('Detached cached rollout uses ZeRO2')
    (output, initial) = (Path(args.output_dir).resolve(), Path(model_args.model_id).resolve())
    if output == initial or initial in output.parents:
        raise ValueError('The output directory must be separate from the pretrained model directory')
    if not args.resume_from_checkpoint and ((output / 'config.json').exists() or (output / 'LIFE_VLR_CONFIG.json').exists() or any(output.glob('checkpoint-*'))):
        raise FileExistsError('Use a fresh OUTPUT_DIR or explicit resume checkpoint')
    if args.resume_from_checkpoint and (not isinstance(args.resume_from_checkpoint, str)):
        raise ValueError('Resume needs an explicit checkpoint directory')
    path = Path(args.resume_from_checkpoint).resolve() if args.resume_from_checkpoint else initial
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != 'qwen2_5_vl' or config.text_config.hidden_size != 2048 or config.text_config.num_hidden_layers != 36 or config.text_config.attention_dropout:
        raise ValueError('Use Qwen2.5-VL-3B with 36 decoder blocks and zero attention dropout')
    settings = {'life_vlr_' + key: getattr(model_args, 'life_vlr_' + key) for key in SETTING_NAMES}
    if args.resume_from_checkpoint:
        if config.architectures != ['QwenWithLifeVLR'] or config.life_vlr_recipe != RECIPE or config.life_vlr_initial_checkpoint != str(initial) or any((getattr(config, key) != value for (key, value) in settings.items())):
            raise ValueError('Resume requires matching LIFE-VLR settings and pretrained model initialization')
        state = json.loads((path / 'trainer_state.json').read_text())
        if not 0 <= state['global_step'] < 5000 or config.life_vlr_completed_updates != state['global_step']:
            raise ValueError('Resume an unfinished matching 5000-update curriculum checkpoint')
    elif config.architectures != ['Qwen2_5_VLForConditionalGeneration'] or any((hasattr(config, key) for key in ('lvr_start_id', 'life_vlr_enabled', 'life_vlr_recipe', 'reader_context_recipe'))):
        raise ValueError('Initialize from an unmodified pretrained checkpoint with the supported 3B architecture')
    processor = AutoProcessor.from_pretrained(path, min_pixels=data_args.image_min_pixels, max_pixels=data_args.image_max_pixels, local_files_only=True)
    if not args.resume_from_checkpoint:
        for (token, _) in TOKENS:
            processor.tokenizer.add_tokens(token, special_tokens=True)
    for (token, key) in TOKENS:
        token_id = processor.tokenizer.convert_tokens_to_ids(token)
        if args.resume_from_checkpoint and getattr(config, key) != token_id:
            raise ValueError(f'Resume tokenizer/config mismatch: {token}')
        setattr(config, key, token_id)
    previous_generic = {key: value for (key, value) in config.to_dict().items() if key.startswith('life_vlr_generic_')}
    configure_generic(config, processor)
    if args.resume_from_checkpoint and any((getattr(config, key) != value for (key, value) in previous_generic.items())):
        raise ValueError('Resume changed the generic prompt/tokenization')
    for (key, value) in settings.items():
        setattr(config, key, value)
    config.lvr_head = config.latent_end_token = False
    config.loss_lvr_fct = 'mse'
    config.life_vlr_initial_checkpoint = str(initial)
    config.life_vlr_initialization = 'pretrained_3b_backbone'
    config.life_vlr_optimizer_updates = 5000
    config.life_vlr_effective_batch = 32
    config.life_vlr_nominal_sample_uses = 160000
    config.life_vlr_im_start_id = processor.tokenizer.convert_tokens_to_ids('<|im_start|>')
    set_seed(args.seed)
    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    (model, loading) = QwenWithLifeVLR.from_pretrained(path, config=config, torch_dtype=dtype, attn_implementation='sdpa' if args.disable_flash_attn2 else 'flash_attention_2', local_files_only=True, output_loading_info=True)
    issues = {key: loading[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if loading.get(key)}
    if issues:
        raise ValueError(f'LIFE-VLR checkpoint weight loading failed: {issues}')
    config = model.config
    if config.pad_token_id is None:
        config.pad_token_id = processor.tokenizer.pad_token_id
    if model.config.vocab_size < len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))
    replace_qwen_2_5_vl_patch_emb()
    model.model.requires_grad_(True)
    model.lm_head.requires_grad_(True)
    model.visual.requires_grad_(False)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        args.gradient_checkpointing_kwargs = {'use_reentrant': False}
    (data, _) = make_packed_supervised_data_module_lvr(model_id=model_args.model_id, processor=processor, data_args=data_args, training_args=args, latent_end_token=False)
    data['data_collator'] = ManifoldDataCollator(data['data_collator'])
    replace_train_dataloader()
    trainer = QwenLifeVLRTrainer(model=model, processing_class=processor, args=args, **data)
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        manifest = {key: value for (key, value) in config.to_dict().items() if key.startswith('life_vlr_')}
        manifest.update(data_path=data_args.data_path, optimizer_updates=5000, effective_batch=32, nominal_sample_uses=160000, learning_rate=args.learning_rate, world_size=args.world_size, per_device_train_batch_size=args.per_device_train_batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps, seed=args.seed, random_seed=data_args.random_seed, image_min_pixels=data_args.image_min_pixels, image_max_pixels=data_args.image_max_pixels, stages=[{'updates': '1-1000', 'reader': 'full original image/question + Z'}, {'updates': '1001-3000', 'reader': 'original question + Z; no image'}, {'updates': '3001-5000', 'reader': 'original image + generic question + Z; no original question'}], formation='all stages: full original image/question, first lvr_start, no answer or injected ROI teacher', gradient='raw selected-layer predictions on FULL-context differentiable replay in ALL stages', inference='global training histogram mode; no test-time bbox; default full-image/question answer reader')
        (output / 'LIFE_VLR_CONFIG.json').write_text(json.dumps(manifest, indent=2) + '\n')
        processor.save_pretrained(output)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if trainer.state.global_step != 5000:
        raise RuntimeError('LVR + LIFE-VLR training stopped before completing 5000 optimizer updates')
    trainer.save_state()
    model.config.life_vlr_completed_updates = 5000
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer, output_dir=str(output))
    if trainer.is_world_process_zero():
        processor.save_pretrained(output)
        save_layer_statistics(model.config, output)
if __name__ == '__main__':
    train()
