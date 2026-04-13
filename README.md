# Knowledge Graph-Guided Retrieval Augmented Generation

## Quick Start

### Prerequisites
- Python 3.9+
- [Ollama](https://ollama.com/) installed and running
- Ollama models: `ollama pull llama3:8b` and `ollama pull mxbai-embed-large`
- BGE reranker: download `bge-reranker-large` from HuggingFace into `model/bge-reranker-large/`

### Install Dependencies
```sh
pip install -r code/requirements.txt
```

### Data Preparation
Please refer to the [code/preprocess](code/preprocess/readme.md) directory for instructions on KG extraction and entity normalization.

### Run Experiments

All experiments are run via `run_experiments.py` with 4 modes (`naive_rag`, `rag_reranker`, `rag_kg`, `kgrag`) and 2 settings (`distractor`, `fullwiki`).

```sh
cd code

# Single experiment (distractor, default)
python run_experiments.py --mode kgrag --num_samples 500

# Single experiment (fullwiki)
python run_experiments.py --mode kgrag --setting fullwiki --num_samples 500

# Run all experiments (ablation + top-k + normalization impact)
bash run_all.sh
```