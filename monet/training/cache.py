import hashlib
import json
import os
from pathlib import Path

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def data_identity(a):
    return dict(root=str(Path(a.dataset_root).resolve()), files=[dict(path=str(Path(p).resolve()), sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in a.data_path])

def expected_manifest(a, config, count):
    from .pipeline import model_identity
    root = Path(__file__).resolve().parent
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))}
    value = dict(format='monet-multimodel-cache-v1', profile=a.profile, variant=a.variant, kind=a.kind, data=data_identity(a), source=model_identity(a.load_model_path, a.profile), recipe=config.training_recipe, expected_samples=count, settings=dict(latent_size=a.latent_size, alignment_layer=a.alignment_layer, image_resize=a.image_resize, stage1_global=a.sft_stage1_global_img_tokens, stage1_per=a.sft_stage1_per_img_tokens, stage2_global=a.sft_stage2_global_img_tokens, stage2_per=a.sft_stage2_per_img_tokens, attn=a.attn_implementation), code=code)
    value['signature'] = digest(value)
    return value

def cache_path(directory, metadata, kind):
    prefix = 'rep' if kind == 'observations' else 'latent'
    path = Path(directory) / f"{prefix}_all_layers_{metadata['dataset_name']}_{metadata['sample_id']}.pt"
    if path.parent.resolve() != Path(directory).resolve():
        raise ValueError('Unsafe sample cache identifier')
    return path

def valid_cache(path, signature, depth, width, slots=None):
    import torch
    value = torch.load(path, map_location='cpu', weights_only=True)
    tensor = value.get('latent')
    if value.get('training_signature') != signature:
        raise ValueError(f'Cached tensor has incompatible provenance: {path}')
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[0] != depth + 1 or (tensor.shape[2] != width) or (tensor.shape[1] < 1) or (slots is not None and tensor.shape[1] != slots) or (not torch.isfinite(tensor).all()):
        raise ValueError(f'Cached teacher tensor shape/content mismatch: {path}')
    return tensor

def collect_teacher_target(model, inputs, kind, observation_poss=None):
    import torch
    if kind not in ('observations', 'latents'):
        raise ValueError(f'Unknown teacher cache kind: {kind}')
    if inputs['input_ids'].shape[0] != 1:
        raise ValueError('Teacher cache extraction requires batch size one')
    if kind == 'observations':
        if observation_poss is None or len(observation_poss) != 1 or (not observation_poss[0]):
            raise ValueError('No teacher observation positions')
        alignment_poss = observation_poss
    else:
        alignment_poss = [[]]
    with torch.inference_mode():
        output = model(**inputs, latent_mode=kind == 'latents', loss_type=[], alignment_poss=alignment_poss, output_hidden_states=True, return_dict=True)
    if output.hidden_states is None or len(output.hidden_states) != 1:
        raise ValueError('Teacher must return one all-layer tensor per sample')
    return output.hidden_states[0]

def main(argv=None):
    from .train import arguments, configure, load_model
    a = arguments(argv, cache=True)
    import torch
    from transformers import AutoConfig, AutoProcessor
    from .data import MonetCollator, load_training_data
    from .trainer import model_inputs
    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if not torch.cuda.is_available():
        raise RuntimeError('Teacher cache requires a CUDA device')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world > 1:
        torch.distributed.init_process_group('nccl')
    source = a.load_model_path
    destination = Path(a.save_model_path)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    if getattr(config, 'training_profile', None) != a.profile or getattr(config, 'training_variant', None) != a.variant or getattr(config, 'stage', None) != a.stage:
        raise ValueError('Teacher cache source belongs to another profile/branch/stage')
    text = getattr(config, 'text_config', config)
    (depth, width) = (int(text.num_hidden_layers), int(text.hidden_size))
    if a.kind == 'latents':
        if getattr(config, 'monet_completed_updates', None) != 1000:
            raise ValueError('Latent teacher must have completed all 1000 Stage2 optimizer updates')
        if a.variant == 'life_vlr':
            mode = getattr(config, 'life_vlr_formation_layer_mode', None)
            if getattr(config, 'life_vlr_completed_updates', None) != 1000 or type(mode) is not int or (not 1 <= mode < depth) or (not any(getattr(config, 'life_vlr_formation_layer_counts', {}).values())):
                raise ValueError('The LIFE-VLR teacher checkpoint requires a completed formation-layer histogram and modal layer')
    processor = AutoProcessor.from_pretrained(source, use_fast=True, local_files_only=True)
    configure(config, a, processor, restore=True)
    rows = load_training_data(a)
    manifest = expected_manifest(a, config, len(rows))
    marker = destination / 'cache_manifest.json'
    if rank == 0:
        if marker.exists():
            old = json.loads(marker.read_text())
            if old.get('signature') != manifest['signature']:
                raise ValueError('Teacher cache source, data, settings or code changed; use a fresh output')
            if not a.resume:
                raise ValueError('Existing teacher cache requires --resume')
        elif destination.exists() and any(destination.iterdir()):
            raise ValueError('Refusing to adopt nonempty teacher directory without a manifest')
        destination.mkdir(parents=True, exist_ok=True)
        atomic_json(marker, {**manifest, 'complete': False})
    if world > 1:
        torch.distributed.barrier()
    if json.loads(marker.read_text()).get('signature') != manifest['signature']:
        raise ValueError('Ranks disagree on teacher cache provenance')
    collator = MonetCollator(processor, a, include_readers=False, include_regions=False)
    model = None
    completed = 0
    for (index, row) in enumerate(rows):
        if index % world != rank:
            continue
        path = cache_path(destination, row['metadata'], a.kind)
        if path.exists():
            valid_cache(path, manifest['signature'], depth, width)
            completed += 1
            continue
        if model is None:
            model = load_model(a, source, config, processor).to(device)
            model.eval()
            model.gradient_checkpointing_disable()
        batch = collator([row])
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for (k, v) in model_inputs(batch, a.stage).items() if k != 'labels'}
        if 'attention_mask_4d' in inputs:
            inputs['attention_mask_4d'] = {k: v.to(device) for (k, v) in inputs['attention_mask_4d'].items()}
        target = collect_teacher_target(model, inputs, a.kind, batch.get('observation_poss'))
        slots = len(batch['observation_poss'][0]) if a.kind == 'observations' else int(inputs['input_ids'].eq(config.latent_token_id).sum())
        target = target.detach().cpu().contiguous()
        if tuple(target.shape) != (depth + 1, slots, width) or not torch.isfinite(target).all():
            raise ValueError(f'Unexpected teacher tensor {tuple(target.shape)}, expected {(depth + 1, slots, width)}')
        value = {'latent': target, 'metadata_info': path.stem, 'training_signature': manifest['signature']}
        temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
        torch.save(value, temporary)
        temporary.replace(path)
        del target, inputs, batch
        completed += 1
        if completed % a.log_freq == 0:
            print(f'cache rank {rank}: {completed} samples', flush=True)
    if world > 1:
        torch.distributed.barrier()
    if rank == 0:
        missing = [str(cache_path(destination, r['metadata'], a.kind)) for r in rows if not cache_path(destination, r['metadata'], a.kind).is_file()]
        if missing:
            raise RuntimeError(f'Teacher cache incomplete: {missing[:5]}')
        atomic_json(marker, {**manifest, 'complete': True})
        print(f'Completed {a.kind}: {len(rows)} samples -> {destination}', flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
if __name__ == '__main__':
    main()
