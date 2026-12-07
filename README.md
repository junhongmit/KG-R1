<div align="center">

<img src="imgs/capybara.png" alt="KG-R1 hacker capybara" width="180">

### [Efficient and Transferable Agentic Knowledge Graph RAG<br>via Reinforcement Learning](https://arxiv.org/abs/2509.26383)

**NeurIPS 2026**

Junhong Lin<sup>1,†</sup> · Shicheng Liu<sup>1,†</sup> · Jinyeop Song<sup>1</sup> · Song Wang<sup>2</sup> · Julian Shun<sup>1</sup> · Yada Zhu<sup>3</sup>

<sup>1</sup>MIT CSAIL &nbsp; <sup>2</sup>University of Central Florida &nbsp; <sup>3</sup>IBM Research<br>
<sup>†</sup>Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2509.26383-b31b1b.svg)](https://arxiv.org/abs/2509.26383)
[![Conference](https://img.shields.io/badge/NeurIPS-2026-6844a3.svg)](https://neurips.cc/Conferences/2026)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[Overview](#overview) · [Installation](#installation) · [Quick Start](#quick-start) · [Evaluation](#evaluation) · [Adaptation](#adaptation) · [Citation](#citation)

</div>

---

<a id="overview"></a>

## 🦫 Overview

**One agent. Four graph operations. Learn to retrieve while reasoning.**

KG-R1 trains a single language-model agent to explore a knowledge graph, reason over retrieved facts, and answer questions. Instead of coordinating separate planning, retrieval, and answering models, it learns a multi-turn retrieval policy through reinforcement learning.

- **Unified reasoning and retrieval.** The agent decides what to query, incorporates the returned facts, and chooses when to answer.
- **A compact agent.** Our experiments use Qwen2.5-3B and study accuracy and token efficiency against larger-model KG-RAG workflows.
- **Transfer across graphs.** A shared retrieval interface separates the learned policy from the KG backend, enabling transfer to unseen KGs without retraining the agent.

<div align="center">
  <img src="imgs/overview.png" alt="KG-R1 single-agent framework compared with multi-module KG-RAG workflows" width="850">
  <p><em>Replace a fixed multi-module workflow with one agent that learns to interact with a KG.</em></p>
</div>

<details>
<summary><strong>A closer look: multi-turn KG interaction</strong></summary>

<p align="center">
  <img src="imgs/framework.png" alt="Multi-turn reasoning and retrieval in KG-R1" width="850">
</p>

The agent issues graph queries inside `<search>...</search>` tags and receives observations inside `<information>...</information>`. It can continue exploring or return a final answer inside `<answer>...</answer>`. Training combines turn-level rewards with answer-level outcomes.

</details>

### 🕸️ The Graph Interface

For a triple **(head, relation, tail)**, the four core operations are:

| Operation | What it retrieves |
| :--- | :--- |
| `get_tail_relations(entity)` | Outgoing relations: the entity is the head |
| `get_head_relations(entity)` | Incoming relations: the entity is the tail |
| `get_tail_entities(entity, relation)` | Tails reachable from the given head through the relation |
| `get_head_entities(entity, relation)` | Heads connected to the given tail through the relation |

The KG server runs separately from the model and exposes its retrieval endpoint at `http://127.0.0.1:8001/retrieve` by default.

<a id="installation"></a>

## 🛠️ Installation

Run the commands below from the repository root on Linux with NVIDIA GPUs. WSL2 users need GPU-enabled CUDA support. The versions below follow the repository's existing setup; GPU memory requirements depend on the model, batch size, and rollout configuration.

```bash
git clone https://github.com/junhongmit/KG-R1.git
cd KG-R1

conda create -n kgr1 python=3.10
conda activate kgr1

pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install vllm==0.6.3
pip install -e .

conda install -c nvidia cuda-toolkit=12.1
pip install flash-attn --no-build-isolation
pip install wandb fastapi uvicorn requests aiohttp networkx
```

Use a separate environment for the retrieval server:

```bash
conda create -n kg_server python=3.10
conda activate kg_server
pip install fastapi uvicorn pydantic requests transformers datasets huggingface_hub
pip install networkx pandas pyarrow numpy scipy
```

<a id="quick-start"></a>

## 🚀 Quick Start

The CWQ/WebQSP workflow has four stages: prepare data, launch the KG server, train a policy (or supply a trained checkpoint), and evaluate it.

### 📦 1. Prepare CWQ and WebQSP

```bash
conda activate kg_server
bash scripts/setup_data_kg.sh
```

The setup script provides an interactive menu. Choose the datasets and KG resources you need, or the option to set up all datasets. Follow its prompts for any required raw data.

For the Freebase entity-processing pipeline:

```bash
wget -O freebase-rdf-latest.gz \
  http://commondatastorage.googleapis.com/freebase-public/rdf/freebase-rdf-latest.gz

bash scripts/process_entitites_freebase.sh
python scripts/convert_entities.py

python scripts/data_process_kg/cwq_search_augmented_initial_entities.py
python scripts/data_process_kg/webqsp_search_augmented_initial_entities.py
```

> The Freebase RDF dump is large. Check available disk space before downloading and review the processing scripts' input/output paths. The spelling `process_entitites_freebase.sh` matches the filename in this repository.

The processed model inputs are stored as:

```text
data_kg/
├── cwq_search_augmented_initial_entities/
│   ├── train.parquet
│   └── test.parquet
└── webqsp_search_augmented_initial_entities/
    ├── train.parquet
    └── test.parquet
```

The retrieval server also needs the dataset-specific graph resources under `data_kg/`; the Parquet files alone are not sufficient.

### 🔌 2. Start the KG Server

In a separate terminal:

```bash
conda activate kg_server
bash kg_retrieval_launch_cwq.sh
```

Keep this process running during training or evaluation. The launcher configures the data root, enabled KGs, supported actions, and relation-display format. Update these settings if your data layout or server address differs.

### 🧠 3. Train with GRPO

```bash
conda activate kgr1
bash train_grpo_kg_qwen_3b_cwq_f1_turn7.sh
```

This launcher starts from `Qwen/Qwen2.5-3B-Instruct`, uses CWQ training data, and selects **F1 answer rewards with a seven-turn budget**. It writes checkpoints under `verl_checkpoints/` and logs training with Weights & Biases.

The paper includes different answer-reward objectives and turn budgets. Match the checkpoint, reward objective, and evaluation turn budget to the experiment you want to reproduce; the supplied seven-turn F1 launcher is not a substitute for every paper configuration.

> **Before running the training or evaluation launchers:** review their GPU selections, checkpoint paths, batch sizes, logging settings, and server URL. Some launchers set `CUDA_VISIBLE_DEVICES` internally and clear `~/.cache/torch/triton/` at startup. Setting a GPU variable outside those scripts does not override an internal assignment.

<a id="evaluation"></a>

## 📊 Evaluation

Start the KG server first, then activate the `kgr1` environment. Replace the placeholder model/checkpoint paths below with your trained model.

### 🤗 Hugging Face Checkpoints

Five-turn evaluation on CWQ and WebQSP:

```bash
bash eval_scripts/kg_r1_eval_main/eval_qwen_3b_turn5_hf.sh \
  your-org/your-trained-model cwq

bash eval_scripts/kg_r1_eval_main/eval_qwen_3b_turn5_hf.sh \
  your-org/your-trained-model webqsp
```

For a seven-turn configuration:

```bash
bash eval_scripts/kg_r1_eval_main/eval_qwen_3b_turn7_hf.sh \
  your-org/your-trained-model cwq
```

### 💾 Local Training Checkpoints

The local-checkpoint launcher accepts a checkpoint root, a dataset, and an optional checkpoint step:

```bash
bash eval_scripts/kg_r1_eval_main/eval_qwen_3b_turn7_local.sh \
  /path/to/checkpoint_root cwq
```

### 📈 Outputs and Metrics

Evaluation launchers save summary metrics, per-example predictions, and logs under `eval_results/`. Inspect both the aggregate scores and the detailed predictions when comparing configurations. Multi-sample Pass@K summaries are distinct from single-answer evaluation.

The repository also includes standalone [Vanilla, CoT, and self-consistency baselines](baselines/README.md) that connect to an OpenAI-compatible model-serving endpoint:

```bash
export KGR1_BASELINE_OPENAI_API_BASE=http://localhost:7878/v1
export KGR1_BASELINE_OPENAI_API_KEY=EMPTY
export KGR1_BASELINE_OPENAI_MODEL=your-served-model

python -m baselines.vanilla --dataset cwq --num_workers 8
python -m baselines.cot --dataset cwq --num_workers 8
python -m baselines.sc --dataset cwq --num_workers 8 --n_rollouts 8
```

These standalone scripts report normalized string exact match and token-overlap precision/recall/F1 via `baselines/common.py`. These metrics should not be treated as interchangeable with entity-set precision/recall/F1. Use the same answer parsing and scoring protocol for all predictions in a comparison.

<a id="adaptation"></a>

## 🧩 Adaptation

### 🗂️ Bring Your Own Dataset

Use the [CWQ preprocessing script](scripts/data_process_kg/cwq_search_augmented_initial_entities.py) and [WebQSP preprocessing script](scripts/data_process_kg/webqsp_search_augmented_initial_entities.py) as starting points. Adapt the question, answer, initial-entity, and sample-ID fields to your data, then generate the Parquet inputs expected by the training and evaluation loaders.

Keep graph resources and sample identifiers aligned with the retrieval server. Point the launchers' `data.train_files` and `data.val_files` settings to your processed files.

### 🌐 Bring Your Own Knowledge Graph

The learned policy interacts with the graph through the four operations above. To use another KG, adapt the retrieval backend to its graph storage, entity identifiers, and relation names while preserving that interface.

The server entry point is [`kg_r1/search/kg_retrieval_server.py`](kg_r1/search/kg_retrieval_server.py). Its existing data loader expects dataset-specific graph resources, including subgraphs; an arbitrary triples file is not a drop-in replacement.

```bash
conda activate kg_server
python -m kg_r1.search.kg_retrieval_server --help
```

After configuring the backend, point the model to its endpoint using:

```text
actor_rollout_ref.rollout.search.search_url=http://127.0.0.1:8001/retrieve
```

## 🧭 Repository Guide

| Path | Purpose |
| :--- | :--- |
| [`kg_r1/search/`](kg_r1/search/) | KG retrieval backend and server |
| [`verl/`](verl/) | RL training infrastructure |
| [`scripts/data_process_kg/`](scripts/data_process_kg/) | Dataset preprocessing |
| [`eval_scripts/`](eval_scripts/) | Model evaluation launchers |
| [`baselines/`](baselines/) | Standalone prompting baselines and scoring utilities |
| [`imgs/`](imgs/) | Framework illustrations and mascot |

<a id="citation"></a>

## 📚 Citation

If you find KG-R1 useful, please cite our paper:

```bibtex
@article{lin2026kgr1,
  title={Efficient and Transferable Agentic Knowledge Graph RAG via Reinforcement Learning},
  author={Lin, Junhong and Liu, Shicheng and Song, Jinyeop and Wang, Song and Shun, Julian and Zhu, Yada},
  journal={arXiv preprint arXiv:2509.26383},
  year={2026},
  url={https://arxiv.org/abs/2509.26383}
}
```

## 🙏 Acknowledgments

KG-R1 builds on [veRL](https://github.com/volcengine/verl). We thank the developers and maintainers of the open-source models, datasets, and tools used in this work.

## 📜 License

This repository is distributed under the [Apache License 2.0](LICENSE). Third-party models, datasets, and dependencies remain subject to their respective licenses.
