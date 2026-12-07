# Title: LLM-Enhanced Multi-Hypergraph Diffusion Network for API Recommendation

Our paper has been accepted by AAAI 2027! This repository contains the implementation of LeadRec. It uses LLM embeddings and vector quantization to represent mashups and APIs, models substitutable and complementary relationships with contrastive hypergraph learning, and refines API representations through diffusion.

# Code

- `run.py` — Trains and evaluates LeadRec.
- `conf/conf_0_0.01_0.5.yml` — Default dataset and training configuration.
- `data_process/` — Preprocesses the raw data, generates embeddings, and splits the dataset.
- `models/` — Implements vector quantization, contrastive hypergraph convolution, and diffusion refinement.
- `utils/hyper_gen.py` — Constructs the similarity and invocation hypergraphs.
- `metric/rank_metric.py` — Computes Top-K recommendation metrics.

# Dataset (ProgrammableWeb)

- `data/Mashups.csv` — Mashup names, descriptions, categories, and associated APIs.
- `data/APIs.csv` — API names, descriptions, categories, and tags.

The default configuration splits interactions into training, validation, and test sets in a 60/20/20 ratio.

# Run

Place the local DeepSeek-7B-Base model files in `deepseek-7b-base/` under the repository root. The first run uses these files to generate and cache the mashup and API embeddings.

From the `LeadRec` repository root, run the following with Linux Python. On Windows, use WSL.

```bash
python run.py
```

The script saves the best validation checkpoint as `best_checkpoint.pt` in the configured `save_path`, then evaluates it on the test set at K = 5, 10, 15, and 20.
