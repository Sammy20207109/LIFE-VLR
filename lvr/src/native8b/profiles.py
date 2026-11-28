import json
from pathlib import Path
PROFILES = {'base_8b': dict(model_type='qwen3_vl', hidden_size=4096, layers=36)}
VARIANTS = ('origin', 'life_vlr')
RECIPE = 'qwen3_native_life_vlr_v1'

def horizon(variant, profile=None):
    if variant not in VARIANTS:
        raise ValueError('Unsupported training variant')
    return 5000

def curriculum(variant, total_steps=None):
    if total_steps is not None and total_steps != 5000:
        raise ValueError('The 8B schedule requires 5000 updates')
    if variant == 'origin':
        return {'full': 5000}
    if variant == 'life_vlr':
        return {'full': 1000, 'question_latent': 2000, 'image_latent': 2000}
    raise ValueError('Unsupported training variant')

def check_checkpoint(path, profile, kind, variant=None, complete=False):
    path = Path(path)
    cfg = json.loads((path / 'config.json').read_text())
    spec = PROFILES[profile]
    text = cfg.get('text_config', cfg)
    if (cfg.get('model_type'), text.get('hidden_size'), text.get('num_hidden_layers')) != (spec['model_type'], spec['hidden_size'], spec['layers']):
        raise ValueError('Expected Qwen3-VL-8B (4096 hidden size, 36 decoder layers)')
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        if not (path / name).is_file():
            raise FileNotFoundError(name)
    if not any(((path / name).is_file() for name in ('preprocessor_config.json', 'processor_config.json'))):
        raise ValueError('Missing image processor configuration')
    index = path / 'model.safetensors.index.json'
    files = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.is_file() else ['model.safetensors']
    for name in files:
        if Path(name).name != name or not (path / name).is_file():
            raise ValueError('Missing or invalid weight shard')
    if kind == 'base':
        if cfg.get('architectures') != ['Qwen3VLForConditionalGeneration'] or cfg.get('life_vlr_recipe'):
            raise ValueError('Start from the pretrained Qwen3-VL backbone')
    elif kind == 'trained':
        if cfg.get('life_vlr_variant') != variant or cfg.get('life_vlr_recipe') != RECIPE:
            raise ValueError('Checkpoint variant or recipe mismatch')
        if cfg.get('life_vlr_schedule') != curriculum(variant):
            raise ValueError('Checkpoint schedule mismatch')
        if complete and cfg.get('life_vlr_completed_updates') != 5000:
            raise ValueError('Training is incomplete')
    else:
        raise ValueError('Unsupported checkpoint kind')
    return (cfg, files)
