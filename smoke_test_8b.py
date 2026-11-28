"""Check native 8B backends using small random CPU models."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def config():
    from transformers import Qwen3VLConfig
    return Qwen3VLConfig(
        text_config=dict(vocab_size=96, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=256, attention_dropout=0., pad_token_id=0, eos_token_id=2,
            rope_parameters=dict(rope_type='default', rope_theta=10000., mrope_interleaved=True,
                                 mrope_section=[2, 1, 1])),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
            in_channels=3, patch_size=2, spatial_merge_size=2, temporal_patch_size=2,
            out_hidden_size=32, num_position_embeddings=16, deepstack_visual_indexes=[0]),
        image_token_id=10, vision_start_token_id=11, vision_end_token_id=12, video_token_id=14,
        pad_token_id=0, eos_token_id=2, tie_word_embeddings=False)


def parser_checks(family):
    import run
    previous = Path.cwd()
    try:
        os.chdir(ROOT / family)
        for method in run.METHODS:
            if not method.startswith(family):
                continue
            a = run.arguments(method, ['--backbone', '8b'])
            for step in run.build_plan(method, a):
                values = list(map(str, step.options))
                if family == 'monet':
                    from training.train import arguments
                    arguments(values, cache=step.module.endswith('.cache'))
                else:
                    from transformers import HfArgumentParser
                    from src.native8b.train import MethodArguments, DataArguments, TrainingArguments
                    index = values.index('--deepspeed'); del values[index:index + 2]
                    values[values.index('--bf16') + 1] = 'False'
                    values += ['--use_cpu', 'True']
                    _, _, training = HfArgumentParser((MethodArguments, DataArguments, TrainingArguments)).parse_args_into_dataclasses(values)
                    assert training.per_device_train_batch_size == 4
    finally:
        os.chdir(previous)
    print('PASS:', family, '8B command arguments', flush=True)


def lvr(variant):
    import torch
    from src.native8b.modeling import MODEL_CLASSES
    from src.native8b.common import context_for_step
    cfg = config(); cfg.life_vlr_variant = variant
    cfg.life_vlr_rank, cfg.life_vlr_top_tokens = 2, 4
    cfg.life_vlr_latent_steps, cfg.life_vlr_bbox_max_tokens = 4, 4
    cfg.lvr_start_id, cfg.lvr_id, cfg.lvr_latent_end_id, cfg.lvr_end_id = 20, 21, 22, 23
    cfg.life_vlr_im_start_id = 13
    cfg.life_vlr_generic_prefix_ids, cfg.life_vlr_generic_suffix_ids = [13, 4], [15, 13, 7]
    cfg._attn_implementation = 'eager'
    model = MODEL_CLASSES['qwen3_vl'](cfg).train()
    model.model.visual.requires_grad_(False)
    model.gradient_checkpointing_enable({'use_reentrant': False})
    ids = torch.tensor([[13, 4, 11, 10, 10, 10, 10, 12, 5, 6, 13, 7, 20, 21, 21, 23, 8, 9, 2]])
    labels = ids.clone(); labels[:, :12] = -100
    data = dict(input_ids=ids.repeat(4, 1), attention_mask=torch.ones_like(ids).repeat(4, 1),
        labels=labels.repeat(4, 1), pixel_values=torch.randn(64, 24), image_grid_thw=torch.tensor([[1, 4, 4]] * 4),
        roi_token_groups=[[torch.tensor([0, 1])] for _ in range(4)])
    for step in ((0, 1000, 3000) if variant == 'life_vlr' else (0,)):
        model.zero_grad(set_to_none=True)
        output = model(**data, life_vlr_step=step)
        assert torch.isfinite(output.loss)
        output.loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model.language_model.parameters())
        assert all(p.grad is None for p in model.model.visual.parameters())
        assert model.model.rope_deltas is None
        if variant == 'life_vlr':
            context = context_for_step(variant, step)
            assert (model._life_vlr_metrics['reader_image_tokens'] == 0) == (context == 'question_latent')
    print('PASS: lvr 8B', variant, 'batch-four checkpointed forward/backward', flush=True)


def monet(variant):
    import torch
    from training.modeling import get_model_class
    from training.trainer import latent_only_loss
    from src.utils import build_4d_attn
    cfg = config(); cfg.vocab_size = 96; cfg.use_cache = False
    cfg._attn_implementation = 'eager'
    cfg.latent_start_id, cfg.latent_token_id, cfg.latent_end_id = 20, 21, 22
    cfg.answer_start_pattern = [13, 7]
    cfg.life_vlr_projection_rank = cfg.life_vlr_region_rank = 2
    cfg.life_vlr_top_k = 4; cfg.life_vlr_beta = .2; cfg.life_vlr_formation_layer_mode = 1
    model = get_model_class('qwen3_vl', variant)(cfg).train()
    model.model.visual.requires_grad_(False)
    question = [13, 4, 11, 10, 10, 10, 10, 12, 5, 6, 13, 7]
    block = [11, 10, 10, 10, 10, 12, 20, 21, 21, 22, 24, 8, 25, 9]
    ids = torch.tensor([question + block + block + [2]]).repeat(2, 1)
    tokens = {k: torch.tensor([v]) for k, v in dict(v_start=11, v_end=12, img_pad=10,
        abs_start=20, abs_pad=21, abs_end=22, obs_start=24, obs_end=25).items()}
    tokens['ans_start'] = torch.tensor([13, 7])
    causal, _ = build_4d_attn(ids, torch.ones_like(ids), tokens, latent_can_see_all_previous=True, return_type='bool')
    data = dict(input_ids=ids, attention_mask=torch.ones_like(ids), attention_mask_4d={'full_attention': causal},
        pixel_values=torch.randn(96, 24), image_grid_thw=torch.tensor([[1, 4, 4]] * 6))
    if variant == 'life_vlr':
        data['life_vlr_region_features'] = [[torch.randn(4, 32, requires_grad=True) for _ in range(2)] for _ in range(2)]
    out = model(**data, latent_mode=True, output_hidden_states=True, return_dict=True)
    assert len(out.hidden_states) == 2 and all(value.shape == (5, 4, 32) for value in out.hidden_states)
    positions = [(row == 8).nonzero().flatten().tolist() for row in ids]
    labels = ids.new_full(ids.shape, -100); labels[:, -2:] = ids[:, -2:]
    model.gradient_checkpointing_enable({'use_reentrant': False})
    replay = model(**data, latent_mode=False, ce_patch_pos=out.ce_patch_pos, ce_patch_vec=out.ce_patch_vec,
        labels=labels, alignment_poss=positions, teacher_hidden_states_for_alignment=[torch.randn(5, 2, 32) for _ in range(2)],
        loss_type=['ce', 'alignment'], return_dict=True)
    assert torch.isfinite(replay.loss)
    alignment = replay.loss_dict['alignment']
    grad = torch.autograd.grad(alignment, out.ce_patch_vec, retain_graph=True)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    total = replay.loss + 2 * latent_only_loss(out.ce_patch_vec, 2 * alignment)
    if variant == 'life_vlr':
        assert out.life_vlr_ground_loss.requires_grad
        total += .1 * out.life_vlr_ground_loss
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model.language_model.parameters())
    assert all(p.grad is None for p in model.model.visual.parameters())
    if variant == 'life_vlr':
        assert all(region.grad is None for group in data['life_vlr_region_features'] for region in group)
    print('PASS: monet 8B', variant, 'batch-two native latent and alignment gradients', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--family', choices=('lvr', 'monet'), required=True)
    p.add_argument('--variant', choices=('origin', 'life_vlr'))
    a = p.parse_args()
    if a.variant is None:
        for variant in ('origin', 'life_vlr'):
            subprocess.run([sys.executable, __file__, '--family', a.family, '--variant', variant], check=True)
        return
    sys.path.insert(0, str(ROOT / a.family))
    import torch
    torch.set_num_threads(1); torch.manual_seed(42)
    if a.variant == 'origin':
        parser_checks(a.family)
    (lvr if a.family == 'lvr' else monet)(a.variant)


if __name__ == '__main__':
    main()
