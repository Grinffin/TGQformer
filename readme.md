# TGQformer (dynaqc3)

This repository contains the DynaQ C3 training and evaluation code used for image-to-image retrieval experiments.

**Quickstart**

- Create the conda environment (recommended):

  conda env create -f environment.yml
  conda activate TGQformer

- Download the required pretrained models:

  - Qwen3-Embedding-0.6B: download from https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/main and place the files under `qwen3-embedding/`.
  - CLIP: download from https://huggingface.co/openai/clip-vit-base-patch32/tree/main and place the files under `clip/`.

- Edit the config file you want to use in `configs/` (default used in examples: `configs/config_10700_dynaqc3v2.yaml`).
- Prepare datasets and images under `data/` and `images_*` paths used by the config.

Training (multi-GPU example)

- Launch multi-GPU training using torchrun:

  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 main.py --model dynaqc3v2 --use_lora --scheduler cosine --config configs/config_10700_dynaqc3v2.yaml --num_query_tokens 3

Single-GPU evaluation

- For evaluation on a single GPU, provide `--eval` and `--eval_ckpt_path`:

  CUDA_VISIBLE_DEVICES=0 python main.py --eval --model dynaqc3v2 --eval_ckpt_path /path/to/checkpoint.pth --config configs/config_10700_dynaqc3v2.yaml

Notes on distributed launches

- The repository uses `torch.distributed` for global InfoNCE computations. For multi-node or advanced launches, set the usual environment variables (`MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, `RANK`, etc.) when using `env://` rendezvous.

Reproducible environment

- An `environment.yml` file is provided with pinned versions for the core dependencies used during development. Use `conda env create -f environment.yml` to reproduce the environment.

Files of interest

- `main.py` — CLI entrypoint that routes to training or evaluation scripts.
- `train_dynaq_c3.py` — main training and evaluation loop for DynaQ C3.
- `data/dataset_withcate.py` & `data/dataset.py` — dataset loaders and collate functions.
- `model/multimodal_dynaq_cate.py` — DynaQ model implementation.
- `utils/distributed.py` — distributed helper functions and global InfoNCE loss.

License & citation

- This repo is provided as-is for reproducibility and artifact badge purposes. See individual files for more details.
