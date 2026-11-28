<div align="center">

# LIFE-VLR
### Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning

<p align="center">
  <a href="PAPER_URL">
    <img src="https://img.shields.io/badge/📄_Paper-B31B1B?style=for-the-badge" alt="Paper">
  </a>
  &nbsp;
  <a href="CHECKPOINT_URL">
    <img src="[https://img.shields.io/badge/🤗_Checkpoints-FFD21E?style=for-the-badge&logoColor=black](https://huggingface.co/collections/LinYuanMo/life-vlr)" alt="Checkpoints">
  </a>
</p>

</div>

## Method

<!-- Replace figures/method.svg with the method figure, or update the image path below. -->
<p align="center">
  <img src="method.png" alt="Method overview" width="100%">
</p>

## Installation

Use a separate Python environment for each backbone. Run commands from the repository root.

```bash
# Qwen2.5-VL-3B-Instruct
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install flash-attn==2.7.3 --no-build-isolation
```

```bash
# Qwen3-VL-8B-Instruct
python -m venv .venv-8b
source .venv-8b/bin/activate
pip install -r requirements_8b.txt
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

```bash
# Qwen3.5-27B
python -m venv .venv-27b
source .venv-27b/bin/activate
pip install -r requirements_27b.txt
```

## Data preparation

Place the pretrained model, tokenizer, and processor files in `assets/base_model/` (3B), `assets/base_model_8b/` (8B), or `assets/base_model_27b/` (27B). Use `--model` to select another directory.

Run `python make_example.py` to generate examples of the data format, then replace them with the training data:

- **LVR:** `assets/lvr_meta.json` lists annotation files and image folders. Metadata paths are relative to `lvr/`; sample image paths are relative to their image folder.
- **MONET:** `assets/monet_train.json` contains the training conversations. Image paths are relative to `assets/`, or the directory selected with `--images`.

[make_example.py](make_example.py) shows the complete sample formats.

## Training

Activate the environment for the selected backbone. The following commands use eight GPUs.

```bash
# 3B
python train_lvr.py
python train_lvr_life_vlr.py
python train_monet.py
python train_monet_life_vlr.py
```

```bash
# 8B
python train_lvr.py --backbone 8b
python train_lvr_life_vlr.py --backbone 8b
python train_monet.py --backbone 8b
python train_monet_life_vlr.py --backbone 8b
```

```bash
# 27B
python train_lvr.py --backbone 27b
python train_lvr_life_vlr.py --backbone 27b
python train_monet.py --backbone 27b
python train_monet_life_vlr.py --backbone 27b
```

| Training duration | 3B | 8B | 27B |
|---|---:|---:|---:|
| LVR | 5,000 updates | 5,000 updates | 2,500 updates |
| MONET Stage1 | 4 epochs | 4 epochs | 1 epoch |
| MONET Stage2 | 1,000 updates | 1,000 updates | 500 updates |
| MONET Stage3 | 1,000 updates | 1,000 updates | 500 updates |

MONET automatically prepares a shared Stage1 checkpoint and observation cache for each backbone. Each branch then trains Stage2, prepares its latent cache, and trains Stage3.

For custom paths:

```bash
python train_lvr_life_vlr.py --backbone 27b \
  --model assets/base_model_27b \
  --data assets/lvr_meta.json \
  --output outputs/lvr_life_vlr_27b
```

Checkpoints are saved under `outputs/<method>/` for 3B and `outputs/<method>_<size>/` for 8B/27B. MONET saves its final checkpoint in `stage3/`.

## Acknowledgements

This implementation builds on LVR, MONET, Transformers, and DeepSpeed.

## Citation

<!-- Add the paper link and citation here. -->
