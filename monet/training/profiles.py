from dataclasses import dataclass

@dataclass(frozen=True)
class Profile:
    model_type: str = 'qwen2_5_vl'
    hidden_size: int = 2048
    num_hidden_layers: int = 36
PROFILES = {'base_3b': Profile(), 'base_8b': Profile(model_type='qwen3_vl', hidden_size=4096, num_hidden_layers=36), 'base_27b': Profile(model_type='qwen3_5', hidden_size=5120, num_hidden_layers=64)}

def validate_config(config, profile):
    expected = PROFILES[profile]
    text = config.get('text_config', config)
    if (config.get('model_type'), text.get('hidden_size'), text.get('num_hidden_layers')) != (expected.model_type, expected.hidden_size, expected.num_hidden_layers):
        raise ValueError(f'Checkpoint does not match {profile}: expected {expected.model_type}, {expected.hidden_size} hidden size, {expected.num_hidden_layers} decoder layers')
