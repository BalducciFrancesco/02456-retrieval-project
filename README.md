# 02456 Retrieval Project

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py retriever=tf_idf dataset=fiqa   # TF-IDF on FiQA
python main.py retriever=bm25 dataset=squad    # BM25 on SQuAD
python main.py retriever=dpr dataset=fiqa      # DPR: grid search, final training, attention maps
python main.py retriever=bm25 top_k=20         # Override a config value
```

Bare `python main.py` runs the defaults in `config/fiqa_experiment.yaml` (DPR on SQuAD), which trains the full 16-configuration grid search and is slow on CPU.

Each run prints recall@k, precision@k and MRR for the train, validation and test splits. Settings are managed with Hydra in `config/`; `seed` fixes the Python and PyTorch seeds.

## Structure

```
config/           Experiment, dataset, retriever, and model settings.
main.py           Builds the selected retriever, evaluates it, and plots DPR attention maps.
src/
├── data_utils/   Dataset loading, corpus, document and query classes.
├── retrievers/   Retriever base class, TF-IDF, BM25, DPR and the Transformer encoder.
├── training/     DPR grid search and contrastive training loop.
├── evaluation/   Recall@k, Precision@k and MRR.
└── analysis/     Attention map extraction and plotting.
```
