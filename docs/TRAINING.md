# RIZQEN model training — research prototype

RIZQEN's current model is a small decoder-only Transformer initialized with random weights. It is an educational research system, **not a ChatGPT-level model** and not yet an instruction-following assistant.

## 1. Install

Use Python 3.11 or newer in a dedicated virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-training.txt
```

For NVIDIA GPUs, install the PyTorch build that matches the machine's CUDA setup using the official PyTorch selector. CPU mode is suitable for smoke tests but is slow for meaningful pretraining.

## 2. Prepare a lawful corpus

Put UTF-8 plain text in a local file such as `data/english_corpus.txt`. Only use public-domain text, appropriately licensed datasets, or material RIZQEN has explicit rights to use. Keep source names, licence, version, retrieval date and any required attribution in a dataset manifest. Do not commit large datasets or private/personal information to GitHub.

## 3. Start a new experiment

```bash
python -m rizqen_ai.training.train --data data/english_corpus.txt --steps 100 --batch-size 2 --block-size 64 --eval-interval 20 --device cpu --out checkpoints/rizqen-experiment.pt
```

The trainer records the corpus SHA-256, byte counts, device, training-step count and final train/validation losses. It also prints a short generated sample. That sample is a diagnostic of an untrained or partially trained byte model, not an assistant answer.

## 4. Resume an experiment

```bash
python -m rizqen_ai.training.train --data data/english_corpus.txt --steps 100 --batch-size 2 --block-size 64 --eval-interval 20 --resume checkpoints/rizqen-experiment.pt --out checkpoints/rizqen-experiment.pt
```

`--steps` means additional steps for this run. Resume restores model weights and optimizer state. The model configuration must match the checkpoint. Keep the same corpus when continuing an experiment; the recorded SHA-256 lets you check whether the corpus changed.

## 5. What the metrics mean

The model predicts the next UTF-8 byte. Training and validation loss measure next-byte prediction on held-out portions of the supplied text. Lower validation loss can indicate that the model is learning patterns in that corpus; it does **not** establish factual accuracy, reasoning, safety, instruction following or general assistant quality.

The byte tokenizer is intentionally simple and inefficient. A capable language model needs a well-designed subword tokenizer, much larger and carefully governed datasets, substantial compute, robust evaluation, safety work and instruction tuning.

## 6. Checkpoints and next milestones

Checkpoints include model weights, optimizer state, configuration and experiment metadata. Keep model weights private until reviewed; do not commit large checkpoints to this source repository. The GitHub CPU workflow is only for small reproducibility tests and is not a substitute for GPU training.

Never present a model as RIZQEN-trained unless the training run, dataset provenance, checkpoint and evaluation results are recorded and reproducible.
