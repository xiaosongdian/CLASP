<p align="center">
  <img src="scripts/logo.png" alt="CLASP Logo" width="400">
</p>


<p align="center">
  <strong> A Closed-Loop Behavior Alignment Framework for Social Media Agent Simulation</strong>
</p>
 
<p align="center">
    <a href="https://aclanthology.org/2026.emnlp-main.1426/"><img src="https://img.shields.io/badge/EMNLP_2026-Accepted-b31b1b" alt="EMNLP 2026" /></a>
  <img src="https://img.shields.io/badge/Python-3.8+-blue" />
  <img src="https://img.shields.io/badge/vLLM-Inference-green" />
  <img src="https://img.shields.io/badge/License-Apache-yellow" />
</p>

<p align="center">
📄 <a href="https://aclanthology.org/2026.emnlp-main.1426/">Paper</a> | 🗂️ <a href="https://huggingface.co/datasets/Lions12138/BlueTrack/tree/main">BlueTrack Dataset</a>
</p>




## What is CLASP? 

A closed-loop behavior alignment framework that leverages explicit, dynamically refined personas to bridge users' historical behaviors and subsequent agent actions, ensuring behavioral consistency and temporal adaptability in social media simulation.


## Overview

Large language models (LLMs) provide a powerful foundation for social media simulation, but their utility is fundamentally limited by the accuracy of user behavior modeling. Existing LLM agents exhibit behavioral homogenization and fail to capture users' inherent identities and evolving preferences.

CLASP addresses these challenges through:
- **Explicit Persona Modeling**: Creating dynamically refined user personas from behavioral history
- **Decoupled Dual-Model Design**: Separating persona refinement from action generation
- **Closed-Loop Alignment**: Continual behavior alignment driven by action prediction discrepancies
- **Temporal Adaptability**: Capturing evolving user preferences across time windows

## 📄 Citation

This paper has been accepted at **EMNLP 2026** (Budapest, Hungary).

```bibtex
@inproceedings{li-etal-2026-clasp,
    title = "{CLASP}: A Closed-Loop Behavior Alignment Framework for Social Media Agent Simulation",
    author = "Li, Laisong  and
      Wang, Shanfeng  and
      Xie, Wei  and
      Wang, Zhenhua  and
      Luo, Zhenhao  and
      Wang, Baosheng",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1426/",
    doi = "10.18653/2026.emnlp-main.1426",
    pages = "32590--32609",
    ISBN = "979-8-89176-459-0"
}
```


## Project Structure

```
Clasp_git/
├── src/                          # Core modules
│   ├── config.py                 # Global configuration
│   ├── action_predictor.py      # Action Model: action prediction
│   ├── action_predictor_parallel.py  # Parallel action prediction
│   ├── profile_generator.py     # Persona Model: generation & refinement
│   ├── scorer.py                # Evaluation metrics (F, L, Q)
│   ├── prompts.py               # LLM prompt templates
│   └── window_splitter.py       # Temporal window splitting
│
├── train/                        # Training pipelines
│   ├── dpo/
│   │   └── dpo_pipeline.py      # DPO training pipeline
│   └── sft/
│       ├── sft_data_generator.py    # SFT data generation
│       └── sft_model_trainer.py     # SFT model training
│
├── comparison/                   # Baseline comparison
│   ├── run_baseline_comparison.py   # Multi-baseline evaluation
│   ├── run_baseline_parallel.py     # Parallel evaluation
│   ├── run_dpo_profile_slice_eval.py  # DPO slice evaluation
│   ├── action_predictor_batch.py    # Batch prediction
│   ├── Clasp/
│   │   └── profile_client.py    # Profile service client
│   
├── scripts/                      # Utility scripts
│   ├── start_vllm_baseline_tmux.sh   # Start baseline vLLM service
│   ├── start_vllm_clasp_tmux.sh      # Start CLASP vLLM service
│   └── start_vllm_dpo_slice_tmux.sh  # Start DPO slice service
└── 
```

## Dataset: BlueTrack

**BlueTrack** is a dataset for social behavior analysis and user personality modeling.

### Download
You can download the BlueTrack dataset from the following link:
- 🔗 [BlueTrack Download](https://huggingface.co/datasets/Lions12138/BlueTrack/tree/main)

BlueTrack is a large-scale Bluesky dataset that covers:
- **Long-horizon behaviors**: Multi-window temporal sequences
- **Heterogeneous actions**: Post, reply, repost, like with complete elements
- **Complete action elements**: Timestamps, content, targets, and context

This dataset facilitates realistic social media simulation and evaluation.

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- vLLM (for efficient inference)
- Sentence-Transformers
- PostgreSQL (for data storage)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd Clasp

# Install dependencies
pip install torch transformers vllm sentence-transformers


# Configure model paths in src/config.py
# Set up vLLM services (see scripts/)
```

## Configuration

Key parameters in `src/config.py`:

```python
# Window parameters
WINDOW_SIZE = 10              # Actions per window
NUM_WINDOWS = 5               # Training windows (W0-W4)
NUM_WINDOWS_EVAL_CHAIN = 6    # Evaluation windows (W0-W5)

# Scoring weights
ACTION_WEIGHTS = {
    "post": 0.35,
    "reply": 0.30,
    "repost": 0.20,
    "like": 0.15,
}
ALPHA = 0.6                   # Q = α*F + (1-α)*L

# DPO thresholds
NUM_CANDIDATE_PROFILES = 10   # Candidate profiles per round
TAU_PLUS = 0.06              # Positive pair threshold
TAU_MINUS = -0.02            # Negative pair threshold
DELTA = 0.05                 # Minimum margin

# Model configuration
USE_VLLM_API = True          # Use vLLM for inference
ENABLE_COMMERCIAL_PROFILE = True  # Use GPT-4o-mini for candidates
COMMERCIAL_PROFILE_RATIO = 0.4    # 40% candidates from GPT
```

## Usage

### 1. Data Preparation

We use **BlueTrack**, a large-scale Bluesky dataset covering long-horizon and heterogeneous social behaviors with complete action elements.

```bash
# Split user actions into temporal windows
python -m src.window_splitter \
    --input data/raw/bluetrack_actions.jsonl \
    --output output/windowed/ \
    --window-size 10 \
    --num-windows 5
```

### 2. DPO Training (Persona Model)

```bash
# Run DPO pipeline to generate preference pairs for persona refinement
python -m train.dpo.dpo_pipeline \
    --windowed-root output/windowed/ \
    --split train \
    --output output/dpo/dpo_pairs.jsonl \
    --rounds 2 \
    --workers 10
```

### 3. Model Training (Decoupled Dual-Model)

```bash
# Step 1: Train Action Model (SFT)
python -m train.sft.sft_model_trainer \
    --data output/sft/train_data.jsonl \
    --model-name Meta-Llama-3.1-8B-Instruct \
    --output saves/action_model/

# Step 2: Train Persona Model (DPO)
# Use standard DPO training with generated preference pairs
# This enables closed-loop behavior alignment
```

### 4. Baseline Comparison

```bash
# Start vLLM services
bash scripts/start_vllm_baseline_tmux.sh
bash scripts/start_vllm_clasp_tmux.sh

# Run multi-baseline evaluation
python -m comparison.run_baseline_comparison \
    --split test \
    --windowed-root output/windowed/ \
    --methods static_s0,prefix_refresh,clasp_online,history_only \
    --plot
```

## Evaluation Metrics

### Action Accuracy (F)
Weighted F1 score across action types:
- **Post**: 35%
- **Reply**: 30%
- **Repost**: 20%
- **Like**: 15%

### Semantic Similarity (L)
Cosine similarity between predicted and actual content (for post/reply actions).

### Combined Score (Q)
```
Q = α * F + (1 - α) * L
```
where α = 0.6 (configurable)


## Advanced Features

### Parallel Processing

```python
# Enable parallel action prediction
ACTION_PREDICTION_PARALLEL = True
ACTION_PREDICTION_WORKERS = 10

# Multi-process user evaluation
DPO_USER_PROCESSES = 5
```

### Debug Mode

```python
# Enable detailed LLM call logging
DEBUG_LLM = True
DEBUG_LLM_INCLUDE_ACTIONS = True  # Log action predictions
```

### Hybrid Persona Generation

```python
# Mix local and commercial models for diverse candidate personas
ENABLE_COMMERCIAL_PROFILE = True
COMMERCIAL_PROFILE_RATIO = 0.4  # 40% candidates from GPT-4o-mini
OPENAI_API_KEY = "your-api-key"
OPENAI_BASE_URL = "https://api.openai.com/v1"
```

## Performance Tips

1. **Use vLLM**: Set `USE_VLLM_API = True` for 10-20x faster inference
2. **Parallel Prediction**: Enable `ACTION_PREDICTION_PARALLEL` for multi-threaded action prediction
3. **Multi-Process Evaluation**: Set `DPO_USER_PROCESSES > 1` for parallel user processing
4. **GPU Acceleration**: Use CUDA for Sentence-Transformer scoring (set `DPO_SCORER_DEVICE = "cuda"`)



## Acknowledgments

- Built on Meta's Llama-3.1-8B-Instruct
- Uses vLLM for efficient inference
- Sentence-Transformers for semantic similarity
- DPO training framework (Rafailov et al., 2023)
- BlueTrack dataset from Bluesky social network
