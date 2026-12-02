<div align="center">

# LIFE-VLR
### Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning

<p align="center">
  Hangui Lin<sup>1</sup>, Yan Shu<sup>2</sup>, Zequn Yang<sup>1,3</sup>, Xuanming Shang<sup>1,3</sup>,<br>
  Yuhang Han<sup>1,3,4</sup>, Wenbin Duan<sup>5</sup>, Teng Long<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup> <a href="https://shadoweave.ai/">Shadoweave</a><br>
  <sup>2</sup> <a href="https://unitn.it">University of Trento</a><br>
  <sup>3</sup> <a href="https://sjtu.edu.cn">Shanghai Jiao Tong University</a><br>
  <sup>4</sup> <a href="https://hkust-gz.edu.cn">The Hong Kong University of Science and Technology (Guangzhou)</a><br>
  <sup>5</sup> <a href="https://uir.edu.cn">University of International Relations</a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2611.39353"><img src="https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge" alt="Paper"></a>
  &nbsp;
  <a href="https://huggingface.co/collections/LinYuanMo/life-vlr"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Checkpoints-FFD21E?style=for-the-badge" alt="Checkpoints"></a>
</p>

</div>


Visual latent reasoning uses continuous hidden states as intermediate representations for multimodal tasks. We systematically examine three stages of a latent state's lifecycle: **formation**, **evolution**, and **readout**. We find that earlier decoder layers retain stronger visual alignment, preserving visual focus matters more than cross-step state variation, and task information retained in latent states is underutilized during answer prediction. Guided by these findings, **LIFE-VLR** combines visually aligned layer selection, visual subspace grounding, and a staged readout curriculum. Across nine benchmarks, LVR and MONET, and backbones spanning 3B to 27B parameters, LIFE-VLR improves accuracy in 51 of 54 comparisons by up to 17.35 percentage points and maintains gains after reinforcement learning.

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
```bash
@misc{lin2026lifevlrrevisitingformationevolution,
      title={LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning}, 
      author={Hangui Lin and Yan Shu and Zequn Yang and Xuanming Shang and Yuhang Han and Wenbin Duan and Teng Long},
      year={2026},
      eprint={2611.39353},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.39353}, 
}
```
