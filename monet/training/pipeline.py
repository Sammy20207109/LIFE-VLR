import hashlib
import json
from pathlib import Path
from .profiles import validate_config

def file_identity(path, content=False):
    path = Path(path)
    stat = path.stat()
    if not path.is_file() or stat.st_size < 1:
        raise ValueError(f'Missing or empty file: {path}')
    result = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if content:
        result['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result

def model_identity(path, profile):
    path = Path(path)
    config = json.loads((path / 'config.json').read_text())
    validate_config(config, profile)
    index = path / 'model.safetensors.index.json'
    weights = set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    if not weights or any((Path(name).name != name for name in weights)):
        raise ValueError(f'Invalid weight shard names in {path}')
    file_identity(path / 'tokenizer_config.json')
    return dict(path=str(path.resolve()), metadata={item.name: file_identity(item, True) for item in sorted(path.glob('*.json'))}, weights={name: file_identity(path / name) for name in sorted(weights)})
