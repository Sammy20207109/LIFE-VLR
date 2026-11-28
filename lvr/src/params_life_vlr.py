from dataclasses import dataclass
from src.params import ModelArguments as BaseModelArguments, DataArguments, TrainingArguments

@dataclass
class ModelArguments(BaseModelArguments):
    life_vlr_latent_steps: int = 4
    life_vlr_rank: int = 16
    life_vlr_top_tokens: int = 128
    life_vlr_bbox_max_tokens: int = 128
    life_vlr_ground_weight: float = 0.1
    life_vlr_beta: float = 0.2
