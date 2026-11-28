import torch
from transformers import AutoProcessor, AutoConfig, HfArgumentParser
from src.model.qwen_lvr_model import QwenWithLVR
from src.trainer import QwenLVRSFTTrainer
from src.dataset import make_packed_supervised_data_module_lvr
from src.params import DataArguments, ModelArguments, TrainingArguments
from src.train.train_utils import safe_save_model_for_hf_trainer
from src.train.monkey_patch_forward_lvr import replace_qwen2_5_with_mixed_modality_forward_lvr
from src.train.monkey_patch_patch_emb import replace_qwen_2_5_vl_patch_emb
from src.train.monkey_patch_dataloader import replace_train_dataloader

def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        p.requires_grad = requires_grad

def configure_vision_tower(model, training_args, compute_dtype, device):
    vision_tower = model.visual
    vision_tower.to(dtype=compute_dtype, device=device)
    vision_model_params = model.visual.parameters()
    set_requires_grad(vision_model_params, not training_args.freeze_vision_tower)
    merger_params = model.visual.merger.parameters()
    set_requires_grad(merger_params, not training_args.freeze_merger)

def configure_llm(model, training_args):
    lm_head = model.lm_head.parameters()
    set_requires_grad(lm_head, not training_args.freeze_llm)
    llm_params = model.model.parameters()
    set_requires_grad(llm_params, not training_args.freeze_llm)

def train():
    global local_rank
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    (model_args, data_args, training_args) = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    compute_dtype = torch.float16 if training_args.fp16 else torch.bfloat16 if training_args.bf16 else torch.float32
    if training_args.checkpoint_name:
        model_pth = training_args.checkpoint_name
    else:
        model_pth = model_args.model_id
    from transformers import set_seed
    set_seed(training_args.seed)
    config = AutoConfig.from_pretrained(model_pth, local_files_only=True)
    if model_args.lvr_head or model_args.latent_end_token or training_args.mode_switch_loss:
        raise ValueError('The LVR baseline requires head-free SFT')
    config.latent_end_token = model_args.latent_end_token
    config.lvr_head = model_args.lvr_head
    config.lvr_head_type = model_args.lvr_head_type
    if config.model_type == 'qwen2_5_vl':
        replace_qwen2_5_with_mixed_modality_forward_lvr(coconut=model_args.coconut, lvr_head=model_args.lvr_head, mode_switch_loss=training_args.mode_switch_loss, latent_end_token=model_args.latent_end_token)
        model = QwenWithLVR.from_pretrained(model_pth, config=config, torch_dtype=compute_dtype, attn_implementation='flash_attention_2' if not training_args.disable_flash_attn2 else 'sdpa')
        if model_args.lvr_head:
            model._init_lvr_head(lvr_head_type=model_args.lvr_head_type)
        if model_args.latent_end_token:
            model._init_lvr_latent_end_emb()
            model.config.loss_mode_switch_fct = training_args.loss_mode_switch_fct
        replace_qwen_2_5_vl_patch_emb()
    else:
        raise ValueError('Unsupported backbone')
    model.config.use_cache = False
    model_to_configure = model
    configure_llm(model_to_configure, training_args)
    configure_vision_tower(model_to_configure, training_args, compute_dtype, training_args.device)
    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()
        training_args.gradient_checkpointing_kwargs = {'use_reentrant': False}
    processor = AutoProcessor.from_pretrained(model_args.model_id, min_pixels=data_args.image_min_pixels, max_pixels=data_args.image_max_pixels)
    processor.tokenizer.add_tokens('<|lvr_start|>', special_tokens=True)
    processor.tokenizer.add_tokens('<|lvr|>', special_tokens=True)
    processor.tokenizer.add_tokens('<|lvr_latent_end|>', special_tokens=True)
    processor.tokenizer.add_tokens('<|lvr_end|>', special_tokens=True)
    lvr_id = processor.tokenizer.convert_tokens_to_ids('<|lvr|>')
    lvr_latent_end_id = processor.tokenizer.convert_tokens_to_ids('<|lvr_latent_end|>')
    lvr_start_id = processor.tokenizer.convert_tokens_to_ids('<|lvr_start|>')
    lvr_end_id = processor.tokenizer.convert_tokens_to_ids('<|lvr_end|>')
    model.config.lvr_id = lvr_id
    model.config.lvr_latent_end_id = lvr_latent_end_id
    model.config.lvr_start_id = lvr_start_id
    model.config.lvr_end_id = lvr_end_id
    if model.config.vocab_size < len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))
    model.config.loss_lvr_fct = training_args.loss_lvr_fct
    if training_args.enable_data_packing:
        if training_args.max_instance_per_batch != 1:
            raise ValueError('The 3B recipe requires one example per packed item')
        effective_batch = training_args.world_size * training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
        if effective_batch != 32:
            raise ValueError('The 3B recipe requires an effective batch of 32 examples')
        if model_args.max_lvr_tokens is not None:
            raise NotImplementedError('Fixed-length teacher-token packing is not supported; leave max_lvr_tokens unset')
        else:
            (data_module, total_data_len) = make_packed_supervised_data_module_lvr(model_id=model_args.model_id, processor=processor, data_args=data_args, training_args=training_args, latent_end_token=model_args.latent_end_token)
        if not training_args.max_steps:
            training_args.max_steps = total_data_len // (training_args.gradient_accumulation_steps * training_args.world_size * training_args.per_device_train_batch_size)
        replace_train_dataloader()
    else:
        raise ValueError('Enable packed data for this reproduction recipe')
    trainer = QwenLVRSFTTrainer(model=model, processing_class=processor, args=training_args, **data_module)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_state()
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer, output_dir=training_args.output_dir)
if __name__ == '__main__':
    train()
