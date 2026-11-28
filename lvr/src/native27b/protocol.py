import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PROFILES = {'base_27b': dict(model_type='qwen3_5', hidden_size=5120, layers=64)}
VARIANTS = ('origin', 'life_vlr')
RECIPE = 'qwen35_native_life_vlr_h1_h2_h3_life_vlr_v1'

def horizon(variant, profile=None):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    if variant == 'life_vlr':
        return 2500
    return 2000 if variant in ('h2', 'h3') else 5000

def curriculum(variant, total_steps=None):
    total = horizon(variant) if total_steps is None else total_steps
    if type(total) is not int or total < 1 or (variant == 'life_vlr' and total < 3) or (variant == 'h2' and total < 2):
        raise ValueError(f'Unsupported {variant} training horizon: {total}')
    if variant == 'life_vlr':
        full = max(1, total // 5)
        question = (total - full) // 2
        return {'full': full, 'question_latent': question, 'image_latent': total - full - question}
    if variant == 'h2':
        return {'question_latent': total // 2, 'image_latent': total - total // 2}
    return {'full': total}

def check_checkpoint(path, profile, kind, variant=None, complete=False):
    path = Path(path).resolve()
    cfg = json.loads((path / 'config.json').read_text())
    for filename in ('tokenizer.json', 'tokenizer_config.json'):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    if not any(((path / name).is_file() for name in ('preprocessor_config.json', 'processor_config.json'))):
        raise ValueError(f'{path}: missing native image processor configuration')
    (spec, text) = (PROFILES[profile], cfg['text_config'])
    if cfg.get('model_type') != spec['model_type'] or text.get('hidden_size') != spec['hidden_size'] or text.get('num_hidden_layers') != spec['layers']:
        raise ValueError(f"{path}: does not match {profile}'s native architecture/size")
    index = path / 'model.safetensors.index.json'
    files = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
    for filename in files:
        if not (path / filename).is_file() or (path / filename).stat().st_size == 0:
            raise FileNotFoundError(path / filename)
    arch = cfg.get('architectures', [])
    if cfg.get('lvr_head', False) or cfg.get('latent_end_token', False):
        raise ValueError('Use a head-free fixed-step checkpoint')
    if kind == 'base':
        expected = 'Qwen3_5ForConditionalGeneration'
        if arch != [expected] or cfg.get('life_vlr_recipe'):
            raise ValueError('H1/Enhanced/Origin bootstrap must start from original pretrained weights')
    elif kind == 'origin':
        legacy = 'Qwen3_5WithLVR'
        if not (arch in ([legacy], ['Qwen35LifeVLROrigin']) or (cfg.get('life_vlr_recipe') in (RECIPE, 'qwen3_native_life_vlr_h1_h2_h3_life_vlr_v1') and cfg.get('life_vlr_variant') == 'origin')):
            raise ValueError('H2/H3 require a trained matching Origin, never raw weights or a router/method checkpoint')
        if cfg.get('life_vlr_recipe') and cfg.get('life_vlr_completed_updates') != cfg.get('life_vlr_total_steps', 5000):
            raise ValueError('Origin bootstrap is not finished')
        if any((type(cfg.get(key)) is not int for key in ('lvr_start_id', 'lvr_id', 'lvr_end_id', 'lvr_latent_end_id'))):
            raise ValueError('Origin is missing trained latent token IDs')
    elif kind == 'trained':
        expected = {'origin': 'Qwen35LifeVLROrigin', 'h1': 'Qwen35LifeVLRH1', 'h2': 'Qwen35LifeVLRH2', 'h3': 'Qwen35LifeVLRH3', 'life_vlr': 'Qwen35LifeVLREnhanced'}[variant]
        if arch != [expected] or cfg.get('life_vlr_recipe') != RECIPE or cfg.get('life_vlr_variant') != variant:
            raise ValueError('Checkpoint method/family does not match the requested run')
        schedule = curriculum(variant, cfg.get('life_vlr_total_steps'))
        if cfg.get('life_vlr_schedule', schedule) != schedule:
            raise ValueError('Saved curriculum and training horizon disagree')
        if complete and cfg.get('life_vlr_completed_updates') != sum(schedule.values()):
            raise ValueError('Training has not completed the requested curriculum')
        if variant in ('h1', 'life_vlr'):
            hist = cfg.get('life_vlr_layer_histogram', [])
            if len(hist) != spec['layers'] - 1 or any((type(n) is not int or n < 0 for n in hist)) or (not sum(hist)):
                raise ValueError('Missing/inconsistent GLOBAL formation histogram')
            layer = cfg.get('life_vlr_inference_layer')
            if variant == 'life_vlr':
                fixed = cfg.get('life_vlr_formation_layer')
                if fixed is not None:
                    if type(fixed) is not int or not 1 <= fixed < spec['layers'] or layer != fixed or (cfg.get('life_vlr_inference_policy') != 'fixed_layer_feedback'):
                        raise ValueError('Enhanced inference must match its saved fixed formation layer')
                elif layer != 1 + max(range(len(hist)), key=hist.__getitem__):
                    raise ValueError('Legacy Enhanced inference must use the GLOBAL histogram mode')
            if variant == 'h1' and (type(layer) is not int or not 1 <= layer < spec['layers']):
                raise ValueError('H1 requires its saved fixed nonfinal inference layer')
    else:
        raise ValueError(kind)
    return (cfg, files)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=PROFILES, required=True)
    parser.add_argument('--kind', choices=('base', 'origin', 'trained'), required=True)
    parser.add_argument('--path', required=True)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--complete', action='store_true')
    parser.add_argument('--expected-steps', type=int)
    parser.add_argument('--formation-layer', type=int)
    args = parser.parse_args()
    (cfg, files) = check_checkpoint(args.path, args.profile, args.kind, args.variant, args.complete)
    if args.expected_steps is not None and cfg.get('life_vlr_total_steps') != args.expected_steps:
        raise ValueError(f"Expected {args.expected_steps} training steps, got {cfg.get('life_vlr_total_steps')}")
    if args.formation_layer is not None and (cfg.get('life_vlr_formation_layer') != args.formation_layer or cfg.get('life_vlr_inference_layer') != args.formation_layer):
        raise ValueError('Checkpoint does not use the requested fixed training/inference formation layer')
    print(f"OK {args.profile} {args.kind}: {args.path}; {len(files)} weight shards; method={cfg.get('life_vlr_variant', 'native')}; updates={cfg.get('life_vlr_completed_updates', 'legacy Origin')}")
if __name__ == '__main__':
    main()
