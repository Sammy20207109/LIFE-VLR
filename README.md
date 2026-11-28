<div align="center">

# LIFE-VLR
### Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning

**Training code for LVR and MONET with LIFE-VLR**

[Installation](#installation) · [Data](#data-preparation) · [Training](#training) · [Checks](#checks)

<!-- Teaser figure -->

</div>

## Introduction

LIFE-VLR studies the formation, evolution, and readout of visual latent states. This repository provides four supervised-training entry points: LVR, LVR + LIFE-VLR, MONET, and MONET + LIFE-VLR.

The release supports **Qwen2.5-VL-3B-Instruct** and **Qwen3-VL-8B-Instruct**. Defaults follow the paper's supervised-training settings. The 27B backend, reinforcement learning, and benchmark evaluation are not included.

<!-- Method overview figure -->

## Installation

Use Python 3.10 with CUDA-enabled GPUs. Run the following commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install flash-attn==2.7.3 --no-build-isolation
```

The commands above install the **3B environment**. For **8B**, create a separate environment:

```bash
python -m venv .venv-8b
source .venv-8b/bin/activate
pip install -r requirements_8b.txt
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

The 3B and 8B backends use different Transformers versions; keep their environments separate. Place the pretrained model, tokenizer, and processor files in `assets/base_model/` for 3B or `assets/base_model_8b/` for 8B, or select a local directory with `--model`.

## Data preparation

Create small synthetic examples to inspect the input formats:

```bash
python make_example.py
```

Replace the generated examples with the training data before running experiments.

- **LVR:** use `assets/lvr_meta.json` to list annotation files and image roots. Metadata paths are relative to `lvr/`; sample image paths are relative to their `image_folder`. Samples contain an image, normalized bounding boxes, and question-answer conversations with `<lvr>` markers.
- **MONET:** use `assets/monet_train.json` for interleaved conversations, auxiliary region images, and observation text. Image paths are relative to `--images` (default: `assets/`). Each `(dataset_name, sample_id)` pair must be unique.

See [make_example.py](make_example.py) for complete examples. Synthetic examples only demonstrate the format; they do not reproduce benchmark results.

## Training

### LVR

```bash
# Baseline
python train_lvr.py

# LVR + LIFE-VLR
python train_lvr_life_vlr.py
```

To train 8B in the 8B environment:

```bash
python train_lvr.py --backbone 8b
python train_lvr_life_vlr.py --backbone 8b
```

Both sizes default to 8 GPUs, microbatch 4, accumulation 1, and 5,000 optimizer updates. Each packed item contains one example, giving an effective batch of 32.

### MONET

```bash
# Baseline
python train_monet.py

# MONET + LIFE-VLR
python train_monet_life_vlr.py
```

For 8B, use the 8B environment and add `--backbone 8b`:

```bash
python train_monet.py --backbone 8b
python train_monet_life_vlr.py --backbone 8b
```

The commands automatically prepare and reuse **the same Stage1 checkpoint and observation cache** in `outputs/monet_shared/`. For 8B, shared artifacts are stored separately in `outputs/monet_8b_shared/`. Each branch trains its own Stage2, creates its own latent cache, and trains Stage3 initialized from its backbone's shared Stage1. Caches and checkpoints are never shared across sizes.

| Stage | Duration | 3B batch / accumulation | 8B batch / accumulation |
|---|---:|---:|---:|
| Stage1 | 4 epochs | 8 / 2 | 4 / 4 |
| Stage2 | 1,000 updates | 4 / 4 | 2 / 8 |
| Stage3 | 1,000 updates | 4 / 4 | 2 / 8 |

Defaults use 8 GPUs and an effective batch of 128 in all stages. To prepare the shared model and cache separately:

```bash
python train_monet.py --phase prepare
python train_monet.py --phase branch
python train_monet_life_vlr.py --phase branch
```

Use the same `--model`, `--data`, `--images`, and Stage1 batch settings for both branches. For a different experiment, select a new `--shared-dir` and new branch output directories. Incomplete shared preparation requires a new shared directory.

### Custom paths and memory settings

```bash
python train_lvr_life_vlr.py \
  --model assets/base_model \
  --data assets/lvr_meta.json \
  --output outputs/lvr_life_vlr \
  --microbatch 2 --accumulation 2
```

For MONET, use `--data assets/monet_train.json --images assets`. `--microbatch` overrides all stages; `--stage1-microbatch` overrides Stage1 only. Accumulation is calculated automatically when omitted, preserving the method's effective batch.

Relative command-line paths are resolved from the repository root. Use an empty output directory for each branch. Add `--dry-run` to inspect the commands without starting training, or `--help` to list options.

## Outputs

```text
outputs/
├── lvr/
├── lvr_life_vlr/
├── monet_shared/
│   ├── stage1/
│   └── observations/
├── monet/
│   ├── stage2/
│   ├── latents/
│   └── stage3/
└── monet_life_vlr/
    ├── stage2/
    ├── latents/
    └── stage3/
```

The tree above shows 3B outputs. The 8B branch directories have an `_8b` suffix, and the shared directory is `monet_8b_shared/`. LVR saves its final checkpoint in the method's output directory. MONET's final checkpoint is in `stage3/`. Shared artifacts are checked against their inputs and configuration before reuse.

## Checks

```bash
# Source and training-plan checks; no model weights required
python check.py
python -m unittest discover -s tests -v

# Forward/backward checks with randomly initialized tiny CPU models
python smoke_test.py --family lvr
python smoke_test.py --family monet

# Run these in the 8B environment
python smoke_test_8b.py --family lvr
python smoke_test_8b.py --family monet
```

The executable recipes are [configs/sft_3b.json](configs/sft_3b.json) and [configs/sft_8b.json](configs/sft_8b.json); [run.py](run.py) builds the training commands. These checks do not establish full-scale GPU training performance or benchmark accuracy.

<!-- Results figure -->

## Acknowledgements

This implementation builds on LVR, MONET, Transformers, and DeepSpeed.

## Citation

<!-- Paper link and citation metadata -->
