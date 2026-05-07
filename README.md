# CoT Experiments

This repository contains experiments for studying stability of multi-step reasoning in two settings:

- `training-linear-self-attention-model/`: small PyTorch experiments for training linear attention models on synthetic weight-prediction tasks.
- `learning-algorithms/`: larger experiments for training and evaluating language models on algorithmic reasoning tasks, including CLRS-style graph tasks and LEGO-style datasets.

## Repository Layout

```text
.
├── training-linear-self-attention-model/
│   ├── train.py                  # main training script
│   ├── train*.sh                 # example training commands
│   ├── requirements.txt          # minimal Python dependencies
│   └── data/                     # saved CSV results
└── learning-algorithms/
    ├── train_clrs_text.py        # main CLRS text training script
    ├── evaluate_cot_jacobian.py  # Jacobian evaluation script
    ├── environment.yml           # conda environment for larger experiments
    ├── scripts/                  # example experiment launch scripts
    ├── data/                     # included algorithmic datasets
    ├── clrs_text_tasks/          # CLRS task utilities
    ├── graph_tasks/              # graph data/task generation code
    └── src/                      # models, datamodules, and utilities
```

## Setup

### 1. Linear Self-Attention Experiments

These experiments have a small dependency set.

```bash
cd training-linear-self-attention-model
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Weights & Biases logging is optional. Use `--use_wandb` only if you want online logging.

### 2. Learning Algorithms Experiments

These experiments use larger language models and are intended for a GPU environment.

```bash
cd learning-algorithms
conda env create -f environment.yml
conda activate llama-env
```

If you use gated Hugging Face models, make sure you are logged in:

```bash
huggingface-cli login
```

## Running Experiments

### Train a Linear Attention Model

From `training-linear-self-attention-model/`:

```bash
python train.py \
  --input_dim 10 \
  --n_examples 20 \
  --n_train_tasks 1000000 \
  --n_test_tasks 1000 \
  --T 20 \
  --batch_size 1000 \
  --epochs 1 \
  --device 0
```

You can also use the included scripts:

```bash
sh train.sh
sh train_no_cot.sh
sh train_quadratic.sh 200 0
```

Common options:

- `--no_cot`: train without chain-of-thought supervision.
- `--use_quadratic_functions`: use the nonlinear/quadratic task setup.
- `--use_noise_injection`: inject noise during training.
- `--use_softmax`: use softmax attention instead of linear attention.

### Train on CLRS Text Tasks

From `learning-algorithms/`:

```bash
python train_clrs_text.py \
  --task_names dfs \
  --model_key gpt2 \
  --devices 0 \
  --batch_size 4 \
  --epochs 1 \
  --train_lengths 4 \
  --test_lengths 4
```

For larger model runs, see the scripts in:

```text
learning-algorithms/scripts/train_clrs_text/
learning-algorithms/scripts/train_lego/
```

### Evaluate CoT Jacobians

From `learning-algorithms/`:

```bash
python evaluate_cot_jacobian.py --help
```

Use this script to evaluate Jacobian amplification behavior for trained CLRS models.

## Data

The repository includes several small datasets and result files:

- `training-linear-self-attention-model/data/`: CSVs for test loss and noise stability experiments.
- `learning-algorithms/data/`: LEGO, cyclic LEGO, symmetric LEGO, and symmetry datasets.
- `learning-algorithms/graph_tasks/`: graph generation and graph task generation utilities.

## Outputs

Generated checkpoints, W&B logs, and command outputs are ignored by git. By default, training scripts write to paths such as:

```text
checkpoints/
wandb/
outputs/
```

## Notes

- The linear self-attention code can run on CPU for small tests, but the provided shell scripts assume CUDA devices.
- The learning-algorithms code is GPU-oriented and may download Hugging Face models.
- Start with the smaller examples before launching the full experiment scripts.
