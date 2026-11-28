"""Launch the four supervised-training recipes on 3B, 8B, or 27B backbones."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RECIPES = {size: json.loads((ROOT / f'configs/sft_{size}.json').read_text()) for size in ('3b', '8b', '27b')}
RECIPE = RECIPES['3b']

def recipe_for(a):
    return RECIPES[a.backbone]
METHODS = {'lvr': 'LVR', 'lvr_life_vlr': 'LVR + LIFE-VLR',
           'monet': 'MONET', 'monet_life_vlr': 'MONET + LIFE-VLR'}


@dataclass
class Step:
    name: str
    module: str
    options: list


def arguments(method, argv=None):
    family = 'lvr' if method.startswith('lvr') else 'monet'
    settings = RECIPES['3b']
    p = argparse.ArgumentParser(description=f'Train {METHODS[method]} on a 3B, 8B, or 27B backbone.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--backbone', choices=('3b', '8b', '27b'), default='3b', help='Backbone size and architecture')
    p.add_argument('--model', help='Pretrained model, tokenizer, and processor directory')
    p.add_argument('--data', default=f'assets/{"lvr_meta" if family == "lvr" else "monet_train"}.json',
                   help='LVR metadata file or MONET sample file')
    p.add_argument('--images', default='assets', help='MONET image root; LVR uses its metadata image folders')
    p.add_argument('--output', help='Empty directory for this method')
    p.add_argument('--gpus', type=int, default=settings['gpus'], help='Number of local GPUs')
    p.add_argument('--microbatch', type=int, help='Override per-GPU batch for all stages')
    p.add_argument('--accumulation', type=int, help='Override accumulation; otherwise preserve the effective batch')
    if family == 'monet':
        p.add_argument('--shared-dir',
                       help='Stage1 and observation cache shared by both MONET branches')
        p.add_argument('--stage1-microbatch', type=int, help='Override Stage1 batch only')
        p.add_argument('--stage1-accumulation', type=int, help='Override Stage1 accumulation only')
        p.add_argument('--phase', choices=('all', 'prepare', 'branch'), default='all',
                       help='Prepare shared targets, train this branch, or run both steps')
    p.add_argument('--dry-run', action='store_true', help='Print commands without loading weights or writing files')
    a = p.parse_args(argv)
    a.model = a.model or ('assets/base_model' if a.backbone == '3b' else 'assets/base_model_' + a.backbone)
    a.output = a.output or ('outputs/' + method + ('' if a.backbone == '3b' else '_' + a.backbone))
    if family == 'monet':
        a.shared_dir = a.shared_dir or ('outputs/monet_shared' if a.backbone == '3b' else 'outputs/monet_' + a.backbone + '_shared')
    if a.gpus < 1:
        p.error('GPU count must be positive')
    return a


def local_path(value):
    value = Path(value).expanduser()
    return value if value.is_absolute() else ROOT / value


def relative(value, family):
    return os.path.relpath(local_path(value), ROOT / family)


def batching(a, family, stage=None):
    settings = recipe_for(a)
    recipe = settings[family]
    defaults = recipe[stage] if stage else recipe
    micro = a.microbatch if a.microbatch is not None else defaults['microbatch']
    accumulation = a.accumulation
    if stage == 'stage1':
        micro = a.stage1_microbatch if a.stage1_microbatch is not None else micro
        accumulation = a.stage1_accumulation if a.stage1_accumulation is not None else accumulation
    if micro < 1:
        raise ValueError('Microbatch must be positive')
    pack = recipe['examples_per_pack'] if family == 'lvr' and a.backbone == '27b' else 1
    if pack > 1 and micro != 1:
        raise ValueError('27B uses one packed item per GPU')
    divisor = a.gpus * micro * pack
    if accumulation is None:
        accumulation = defaults['accumulation'] if a.gpus == settings['gpus'] and micro == defaults['microbatch'] else recipe['effective_batch'] // divisor
    if accumulation < 1 or divisor * accumulation != recipe['effective_batch']:
        raise ValueError(f'{family}: GPUs × microbatch × accumulation must equal {recipe["effective_batch"]}')
    return micro, accumulation


def build_plan(method, a):
    settings = recipe_for(a)
    family = 'lvr' if method.startswith('lvr') else 'monet'
    enhanced = method.endswith('life_vlr')
    model, data, images, output = [relative(v, family) for v in (a.model, a.data, a.images, a.output)]
    ds = relative('zero3.json' if family == 'lvr' and a.backbone == '27b' else 'zero2.json', family)
    if family == 'lvr':
        r = settings['lvr']; micro, accumulation = batching(a, family)
        options = ['--model_id', model, '--data_path', data, '--output_dir', output,
            '--coconut', True, '--lvr_head', False, '--latent_end_token', False,
            '--loss_lvr_fct', 'mse', '--loss_lvr_lambda', 0 if enhanced else r['baseline_mse_weight'],
            '--mode_switch_loss', False, '--online_checkpoint', False,
            '--max_steps', r['updates'], '--learning_rate', settings['learning_rate'],
            '--weight_decay', r['weight_decay'], '--warmup_ratio', r['warmup_ratio'],
            '--lr_scheduler_type', r['scheduler'], '--optim', 'adamw_torch',
            '--adam_beta1', settings['adam_beta1'], '--adam_beta2', settings['adam_beta2'],
            '--adam_epsilon', settings['adam_epsilon'], '--max_grad_norm', settings['max_grad_norm'],
            '--bf16', True, '--fp16', False, '--disable_flash_attn2', False,
            '--freeze_vision_tower', True, '--freeze_merger', True, '--freeze_llm', False,
            '--per_device_train_batch_size', micro, '--gradient_accumulation_steps', accumulation,
            '--gradient_checkpointing', True, '--remove_unused_columns', False,
            '--enable_data_packing', True, '--max_packed_tokens', r['packing_tokens'],
            '--long_seq_threshold', 4096, '--max_instance_per_batch', r['examples_per_pack'],
            '--image_min_pixels', r['image_min_pixels'], '--image_max_pixels', r['image_max_pixels'],
            '--report_to', 'none', '--logging_steps', 1, '--save_steps', 1000,
            '--save_total_limit', 5, '--dataloader_num_workers', 4,
            '--seed', settings['seed'], '--data_seed', settings['seed'], '--random_seed', settings['seed'],
            '--deepspeed', ds]
        if a.backbone in ('8b', '27b'):
            unsupported = {'--coconut', '--lvr_head', '--latent_end_token', '--loss_lvr_fct',
                '--loss_lvr_lambda', '--mode_switch_loss', '--online_checkpoint', '--disable_flash_attn2',
                '--freeze_vision_tower', '--freeze_merger', '--freeze_llm'}
            options = [value for index in range(0, len(options), 2)
                       if options[index] not in unsupported for value in options[index:index + 2]]
            options += ['--profile', settings['profile'], '--variant', 'life_vlr' if enhanced else 'origin',
                '--attn_implementation', 'sdpa' if a.backbone == '27b' else 'flash_attention_2', '--latent_steps', settings['life_vlr']['latent_steps'],
                '--subspace_rank', settings['life_vlr']['rank'], '--top_image_tokens', settings['life_vlr']['top_tokens'],
                '--bbox_max_tokens', settings['life_vlr']['bbox_max_tokens'],
                '--ground_weight', settings['life_vlr']['ground_weight'], '--feedback_beta', settings['life_vlr']['beta']]
            if a.backbone == '27b':
                options[options.index('--save_steps') + 1] = 834
                options += ['--origin_packing', True, '--use_liger_kernel', True,
                            '--formation_layer', r['formation_layer']]
            return [Step('train', 'src.native27b.train' if a.backbone == '27b' else 'src.native8b.train', options)]
        if enhanced:
            for name, value in settings['life_vlr'].items():
                options += ['--life_vlr_' + name, value]
        return [Step('train', 'src.train.train_lvr_life_vlr' if enhanced else 'src.train.train_lvr', options)]
    r = settings['monet']; branch = 'life_vlr' if enhanced else 'origin'
    shared = relative(a.shared_dir, family)
    stage1, observations = shared + '/stage1', shared + '/observations'
    stage2, latents, stage3 = [output + '/' + name for name in ('stage2', 'latents', 'stage3')]
    common = ['--profile', settings['profile'], '--dataset_root', images, '--data_path', data,
        '--latent_size', r['latent_slots'], '--alignment_layer', 'all_layers',
        '--attn_implementation', 'sdpa', '--deepspeed', ds, '--seed', settings['seed'],
        '--sft_stage1_global_img_tokens', r['stage1']['total_image_tokens'],
        '--sft_stage1_per_img_tokens', r['stage1']['per_image_tokens'],
        '--sft_stage2_global_img_tokens', r['stage2']['total_image_tokens'],
        '--sft_stage2_per_img_tokens', r['stage2']['per_image_tokens'],
        '--sft_stage3_img_tokens', r['stage3']['total_image_tokens']]
    def train(number, source, destination, variant, extra=()):
        stage = f'stage{number}'; s = r[stage]; micro, accumulation = batching(a, family, stage)
        stage_common = list(common)
        if a.backbone == '27b':
            stage_common[stage_common.index('--deepspeed') + 1] = relative('zero3_cpu.json' if number == 1 else 'zero2_cpu.json', family)
        opts = stage_common + ['--variant', variant, '--stage', 'sft_' + stage,
            '--load_model_path', source, '--save_model_path', destination,
            '--bsz', micro, '--grad_accum_steps', accumulation,
            '--epochs', s['epochs'], '--max_steps', s['updates'], '--ce_emphasize_factor', s['ce_weight'],
            '--alignment_weight', r['alignment_weight'], '--emphasize_latent_weight', r['latent_only_multiplier'],
            '--lr', settings['learning_rate'], '--save_freq', r['save_updates'],
            '--weight_decay', r['weight_decay'], '--warmup_steps', r['warmup_updates'],
            '--lr_scheduler_type', r['scheduler'], '--adam_beta1', settings['adam_beta1'],
            '--adam_beta2', settings['adam_beta2'], '--adam_epsilon', settings['adam_epsilon'],
            '--max_grad_norm', settings['max_grad_norm']] + list(extra)
        if variant == 'life_vlr':
            for name in ('rank', 'top_tokens', 'ground_weight', 'beta'):
                opts += ['--life_vlr_' + name, settings['life_vlr'][name]]
            opts += ['--life_vlr_region_max_tokens', settings['life_vlr']['bbox_max_tokens']]
        return Step('shared.stage1' if number == 1 else stage, 'training.train', opts)
    def cache(kind, source, destination, variant):
        return Step('shared.observations' if kind == 'observations' else 'latents', 'training.cache',
            common + ['--variant', variant, '--kind', kind, '--load_model_path', source,
                      '--save_model_path', destination, '--bsz', 1])
    prepare = [train(1, model, stage1, 'origin'), cache('observations', stage1, observations, 'origin')]
    branch_steps = [train(2, stage1, stage2, branch, ['--teacher_reps_dir', observations]),
        cache('latents', stage2, latents, branch),
        train(3, stage1, stage3, branch, ['--teacher_latent_dir', latents])]
    return prepare if a.phase == 'prepare' else branch_steps if a.phase == 'branch' else prepare + branch_steps


def command(step, gpus):
    return [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(gpus),
            '-m', step.module, *map(str, step.options)]


def identity(path):
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    result = {}
    for p in files:
        stat = p.stat()
        value = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        if p.suffix in ('.json', '.jinja'):
            value['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        result[p.name] = value
    return result


def shared_signature(a, plan):
    settings = recipe_for(a)
    first = next(s for s in plan if s.name == 'shared.stage1')
    payload = {'model': str(local_path(a.model).resolve()), 'weights': identity(local_path(a.model)),
        'data': hashlib.sha256(local_path(a.data).read_bytes()).hexdigest(),
        'images': str(local_path(a.images).resolve()), 'stage1_options': first.options,
        'code': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted((ROOT / 'monet').rglob('*.py'))}, 'recipe': settings}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@contextmanager
def shared_lock(directory):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_json(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def prepare_shared(a, prepare, launch):
    directory = local_path(a.shared_dir)
    signature = shared_signature(a, prepare)
    marker = directory / 'shared.json'
    with shared_lock(directory):
        state = json.loads(marker.read_text()) if marker.exists() else {'signature': signature, 'completed': {}}
        if state.get('signature') != signature:
            raise ValueError('Shared Stage1 inputs, batch settings, or code changed; use a different --shared-dir')
        for step in prepare:
            destination = ROOT / 'monet' / str(step.options[step.options.index('--save_model_path') + 1])
            if step.name in state['completed']:
                target = destination if step.name == 'shared.stage1' else destination / 'cache_manifest.json'
                if identity(target) != state['completed'][step.name]:
                    raise ValueError('Shared checkpoint or cache manifest changed; use a different --shared-dir')
                print(f'Reusing {step.name}', flush=True)
                continue
            if destination.exists() and any(destination.iterdir()):
                raise ValueError('Incomplete shared preparation found; use a new --shared-dir')
            write_json(marker, state)
            launch(step)
            if step.name == 'shared.stage1':
                config = json.loads((destination / 'config.json').read_text())
                if config.get('stage') != 'sft_stage1' or config.get('monet_completed_updates', 0) < 1:
                    raise ValueError('Stage1 did not produce a completed MONET checkpoint')
                weights = list(destination.glob('*.safetensors')) + list(destination.glob('pytorch_model*.bin'))
                if not weights or not (destination / 'tokenizer_config.json').is_file():
                    raise ValueError('Stage1 checkpoint is missing weights or tokenizer files')
                target = destination
            else:
                target = destination / 'cache_manifest.json'
                if json.loads(target.read_text()).get('complete') is not True:
                    raise ValueError('Observation teacher cache is incomplete')
            state['completed'][step.name] = identity(target)
            write_json(marker, state)


def main(method, argv=None):
    a = arguments(method, argv)
    family = 'lvr' if method.startswith('lvr') else 'monet'
    try:
        plan = build_plan(method, a)
        def launch(step):
            cmd = command(step, a.gpus)
            print(shlex.join(['python', *cmd[1:]]), flush=True)
            if not a.dry_run:
                env = os.environ.copy()
                env.update(PYTHONPATH=str(ROOT / family), WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false')
                subprocess.run(cmd, cwd=ROOT / family, env=env, check=True)
        if a.dry_run:
            for step in plan:
                launch(step)
            return
        if not (local_path(a.model) / 'config.json').is_file() or not local_path(a.data).is_file():
            raise ValueError('Prepare the pretrained model and training inputs; see README.md')
        config = json.loads((local_path(a.model) / 'config.json').read_text())
        text = config.get('text_config', config)
        expected = {'3b': ('qwen2_5_vl', 2048, 36), '8b': ('qwen3_vl', 4096, 36), '27b': ('qwen3_5', 5120, 64)}[a.backbone]
        if (config.get('model_type'), text.get('hidden_size'), text.get('num_hidden_layers')) != expected:
            raise ValueError(f'Backbone {a.backbone} requires model type, hidden size, and depth {expected}')
        output = local_path(a.output)
        if not (family == 'monet' and a.phase == 'prepare') and output.exists() and any(output.iterdir()):
            raise ValueError('Use an empty --output directory for each branch')
        protected = [local_path(a.model), local_path(a.data), ROOT / 'lvr', ROOT / 'monet', ROOT / 'configs']
        destinations = [output] + ([local_path(a.shared_dir)] if family == 'monet' else [])
        for dest in destinations:
            for source in protected:
                left, right = dest.resolve(), source.resolve()
                if left == right or left in right.parents or right in left.parents:
                    raise ValueError('Outputs must be separate from model, data, and source directories')
        if family == 'monet':
            shared = local_path(a.shared_dir).resolve(); branch = output.resolve()
            if shared == branch or shared in branch.parents or branch in shared.parents:
                raise ValueError('--shared-dir and --output must be separate directories')
            prep_args = argparse.Namespace(**vars(a)); prep_args.phase = 'prepare'
            prepare = build_plan(method, prep_args)
            if a.phase == 'branch':
                marker = shared / 'shared.json'
                state = json.loads(marker.read_text()) if marker.exists() else {}
                if state.get('signature') != shared_signature(a, prepare) or len(state.get('completed', {})) != 2:
                    raise ValueError('Run --phase prepare with these inputs before --phase branch')
                # Validate both shared artifacts before starting this branch.
                prepare_shared(a, prepare, launch)
            else:
                prepare_shared(a, prepare, launch)
            for step in plan:
                if not step.name.startswith('shared.'):
                    launch(step)
        else:
            for step in plan:
                launch(step)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
