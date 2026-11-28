"""Check training gradients with randomly initialized tiny CPU models."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def check_arguments(family):
    import run
    previous = Path.cwd()
    try:
        os.chdir(run.ROOT / family)
        for method in run.METHODS:
            if not method.startswith(family):
                continue
            plan = run.build_plan(method, run.arguments(method, []))
            for step in plan:
                args = list(map(str, step.options))
                if family == 'monet':
                    from training.train import arguments
                    arguments(args, cache=step.module.endswith('.cache'))
                else:
                    from transformers import HfArgumentParser
                    from src.params import DataArguments, TrainingArguments
                    if method.endswith('life_vlr'):
                        from src.params_life_vlr import ModelArguments
                    else:
                        from src.params import ModelArguments
                    index = args.index('--deepspeed'); del args[index:index + 2]
                    args[args.index('--bf16') + 1] = 'False'
                    args += ['--use_cpu', 'True']
                    _, _, training = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments)).parse_args_into_dataclasses(args)
                    assert training.per_device_train_batch_size == 4
    finally:
        os.chdir(previous)
    print('PASS:', family, 'training command arguments')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--family', choices=('lvr', 'monet'), required=True)
    p.add_argument('--variant', choices=('origin', 'life_vlr'))
    a = p.parse_args()
    if not a.variant:
        for variant in ('origin', 'life_vlr'):
            subprocess.run([sys.executable, __file__, '--family', a.family, '--variant', variant], check=True)
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent / a.family))
    if a.variant == 'origin':
        check_arguments(a.family)
    import torch
    from transformers import Qwen2_5_VLConfig
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=96, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256, attention_dropout=0., pad_token_id=0,
            eos_token_id=2, rope_scaling=dict(type='default', mrope_section=[2, 1, 1])),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
            in_channels=3, patch_size=2, spatial_merge_size=2, temporal_patch_size=2,
            out_hidden_size=32, window_size=8, fullatt_block_indexes=[0, 1]),
        image_token_id=10, vision_start_token_id=11, vision_end_token_id=12,
        video_token_id=14, pad_token_id=0, eos_token_id=2, tie_word_embeddings=False)
    cfg.vocab_size = 96
    cfg.use_cache = False
    cfg._attn_implementation = 'eager'
    cfg.text_config._attn_implementation = 'eager'
    cfg.vision_config._attn_implementation = 'eager'
    if a.family == 'lvr':
        import src.train.train_lvr
        import src.train.train_lvr_life_vlr
        cfg.lvr_head = cfg.latent_end_token = False
        cfg.loss_lvr_fct = 'mse'
        cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_latent_end_id, cfg.lvr_end_id = 20, 21, 22, 23
        cfg.life_vlr_im_start_id = 13
        cfg.life_vlr_generic_prefix_ids, cfg.life_vlr_generic_suffix_ids = [13, 4], [15, 13, 7]
        cfg.life_vlr_rank, cfg.life_vlr_top_tokens = 2, 4
        ids = torch.tensor([[13, 4, 11, 10, 10, 10, 10, 12, 5, 13, 7, 20, 21, 21, 23, 8, 9, 2]])
        labels = ids.clone(); labels[:, :11] = -100
        data = dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
                    pixel_values=torch.randn(16, 24), image_grid_thw=torch.tensor([[1, 4, 4]]))
        # Exercise the paper's per-GPU microbatch of four examples.
        data = {name: value.repeat((4,) + (1,) * (value.ndim - 1)) for name, value in data.items()}
        if a.variant == 'origin':
            from src.model.qwen_lvr_model import QwenWithLVR
            from src.train.monkey_patch_forward_lvr import replace_qwen2_5_with_mixed_modality_forward_lvr
            replace_qwen2_5_with_mixed_modality_forward_lvr(lvr_head=False)
            model = QwenWithLVR(cfg).train()
            for parameter in model.model.visual.parameters(): parameter.requires_grad_(False)
            model.gradient_checkpointing_enable({'use_reentrant': False})
            model.enable_input_require_grads()
            out = model(**data, lvr_tokens=[torch.tensor([0, 1]) for _ in range(4)], return_dict=True)
            loss = out.loss_ce + .1 * out.loss_lvr
            assert torch.isfinite(loss); loss.backward()
        else:
            from src.model.qwen_lvr_life_vlr_model import QwenWithLifeVLR
            from src.train.forward_lvr_life_vlr import context_for_step
            assert [context_for_step(i) for i in (0, 999, 1000, 2999, 3000, 4999)] == [
                'full', 'full', 'question_latent', 'question_latent', 'image_latent', 'image_latent']
            model = QwenWithLifeVLR(cfg).train()
            for parameter in model.model.visual.parameters(): parameter.requires_grad_(False)
            model.gradient_checkpointing_enable({'use_reentrant': False})
            model.enable_input_require_grads()
            for context in ('full', 'question_latent', 'image_latent'):
                model.zero_grad(set_to_none=True)
                out = model(**data, roi_token_groups=[[torch.tensor([0, 1])] for _ in range(4)], combo_readout_context=context)
                assert torch.isfinite(out.loss) and out.loss_lvr.requires_grad
                out.loss.backward()
                assert any(v.grad is not None and v.grad.abs().sum() > 0 for n, v in model.named_parameters() if 'visual' not in n)
        assert all(v.grad is None for n, v in model.named_parameters() if 'visual' in n)
    else:
        from training.modeling import get_model_class
        from training.trainer import latent_only_loss
        from src.utils import build_4d_attn
        cfg.latent_start_id, cfg.latent_token_id, cfg.latent_end_id = 20, 21, 22
        cfg.answer_start_pattern = [13, 7]
        cfg.loss_type = 'ForCausalLMLoss'
        cfg.life_vlr_projection_rank = cfg.life_vlr_region_rank = 2
        cfg.life_vlr_top_k = 4; cfg.life_vlr_beta = .2; cfg.life_vlr_formation_layer_mode = 1
        model = get_model_class('qwen2_5_vl', a.variant)(cfg).train()
        for parameter in model.model.visual.parameters(): parameter.requires_grad_(False)
        question = [13, 4, 11, 10, 10, 10, 10, 12, 5, 6, 13, 7]
        block = [11, 10, 10, 10, 10, 12, 20, 21, 21, 22, 24, 8, 25, 9]
        ids = torch.tensor([question + block + block + [2]])
        tokens = {k: torch.tensor([v]) for k, v in dict(v_start=11, v_end=12, img_pad=10,
            abs_start=20, abs_pad=21, abs_end=22, obs_start=24, obs_end=25).items()}
        tokens['ans_start'] = torch.tensor([13, 7])
        mask, _ = build_4d_attn(ids, torch.ones_like(ids), tokens, latent_can_see_all_previous=True, return_type='bool')
        data = dict(input_ids=ids, attention_mask=torch.ones_like(ids), attention_mask_4d={'full_attention': mask},
            pixel_values=torch.randn(48, 24), image_grid_thw=torch.tensor([[1, 4, 4]] * 3))
        if a.variant == 'life_vlr':
            data['life_vlr_region_features'] = [[torch.randn(4, 32, requires_grad=True) for _ in range(2)]]
        out = model(**data, latent_mode=True, output_hidden_states=True, return_dict=True)
        assert out.hidden_states[0].shape == (5, 4, 32)
        labels = ids.new_full(ids.shape, -100); labels[0, -2:] = ids[0, -2:]
        positions = [(ids[0] == 8).nonzero().flatten().tolist()]
        model.gradient_checkpointing_enable({'use_reentrant': False})
        replay = model(**data, latent_mode=False, ce_patch_pos=out.ce_patch_pos, ce_patch_vec=out.ce_patch_vec,
            labels=labels, alignment_poss=positions, teacher_hidden_states_for_alignment=[torch.randn(5, 2, 32)],
            loss_type=['ce', 'alignment'], return_dict=True)
        assert torch.isfinite(replay.loss)
        alignment = replay.loss_dict['alignment']
        grad = torch.autograd.grad(alignment, out.ce_patch_vec, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        loss = replay.loss + 2 * latent_only_loss(out.ce_patch_vec, 2 * alignment)
        if a.variant == 'life_vlr':
            assert out.life_vlr_ground_loss.requires_grad
            loss = loss + .1 * out.life_vlr_ground_loss
        loss.backward()
        assert any(v.grad is not None and v.grad.abs().sum() > 0 for n, v in model.named_parameters() if 'visual' not in n)
        assert all(v.grad is None for n, v in model.named_parameters() if 'visual' in n)
    print('PASS:', a.family, a.variant, 'tiny forward/backward')


if __name__ == '__main__':
    main()
