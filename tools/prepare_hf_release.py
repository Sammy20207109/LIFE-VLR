"""Copy inference files to a clean release folder without optimizer state."""
import argparse
import json
from pathlib import Path
import re
import shutil

METHODS = ('lvr', 'lvr_life_vlr', 'monet', 'monet_life_vlr')
INFERENCE_FILES = {
    'config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
    'preprocessor_config.json', 'processor_config.json', 'video_preprocessor_config.json',
    'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt',
    'chat_template.jinja', 'chat_template.json', 'model.safetensors.index.json',
    'FORMATION_LAYER_COUNTS.json',
}
SECRET_KEYS = {'api_key', 'access_token', 'hf_token', 'password', 'secret_key'}
LOCAL_PATH = re.compile(r'/(?:home|volume|mnt|dockerx|Users|tmp)/[^\s\x27\x22]*')


def clean_metadata(value):
    if isinstance(value, dict):
        return {key: clean_metadata(item) for key, item in value.items()
                if key.lower() not in SECRET_KEYS and key not in ('_name_or_path', 'name_or_path')}
    if isinstance(value, list):
        return [clean_metadata(item) for item in value]
    if isinstance(value, str):
        return LOCAL_PATH.sub('[local-path]', value)
    return value


def prepare(source, destination, method, backbone):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Use a release directory separate from the checkpoint')
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('The release directory must be empty')
    config = json.loads((source / 'config.json').read_text())
    if not (source / 'tokenizer_config.json').is_file():
        raise ValueError('Missing tokenizer files; save the checkpoint processor before publishing')
    index = source / 'model.safetensors.index.json'
    weights = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.is_file() else ['model.safetensors']
    for name in weights:
        if Path(name).name != name or not (source / name).is_file():
            raise ValueError('Expected complete, consolidated safetensors weights')
    names = sorted(INFERENCE_FILES | set(weights))
    for name in names:
        file = source / name
        if file.is_symlink():
            raise ValueError('Use a checkpoint with regular inference files')
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        file = source / name
        if not file.is_file():
            continue
        if file.suffix == '.json':
            (destination / name).write_text(json.dumps(clean_metadata(json.loads(file.read_text())), ensure_ascii=False, indent=2) + '\n')
        else:
            shutil.copyfile(file, destination / name)
    title = method.replace('_life_vlr', ' + LIFE-VLR').upper()
    card = f'''---
tags:
- visual-latent-reasoning
- life-vlr
---
# {title} ({backbone.upper()})

Inference weights for {title}. Use the matching LIFE-VLR source backend and dependency environment.
Standard AutoModel generation does not implement this model's latent reasoning protocol.

The release contains inference files only. It is not a training-resume checkpoint.
'''
    (destination / 'README.md').write_text(card)
    if any(key.startswith(('o10', 'h123', 'monet_multimodel')) for key in config):
        print('Legacy checkpoint metadata detected: verify compatibility with the matching source version before publishing.')
    print('Prepared inference release:', destination.name)
    print('Check the model card, loading behavior, and JSON metadata before upload.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--backbone', choices=('3b', '8b', '27b'), required=True)
    a = p.parse_args()
    prepare(a.source, a.destination, a.method, a.backbone)


if __name__ == '__main__':
    main()
