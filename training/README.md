# RIZQEN-0.1 research training prototype

This is the first from-scratch language-model experiment in the RIZQEN AI repository. It implements a small decoder-only Transformer in PyTorch with a UTF-8 byte tokenizer (256 token IDs plus special handling through fixed byte IDs).

**This is a research prototype, not a competitive assistant.** A tiny run on a small text file only proves that the training pipeline works. It will not produce GPT-level intelligence. No pretrained model weights are used.

## Requirements

Python 3.11+ and PyTorch. Install the optional training dependencies:

```bash
pip install -r requirements-training.txt
```

## Prepare data

Create a plain UTF-8 text file named `data/train.txt`. Use text you own or are licensed to use. Do not include private messages, personal data, copyrighted books copied without permission, or scraped material whose terms prohibit training.

For a meaningful model, the corpus must be much larger and carefully cleaned/deduplicated. The included directory intentionally contains no fabricated training corpus.

## Run a small smoke experiment

```bash
python -m rizqen_ai.training.train --data data/train.txt --steps 100 --batch-size 8 --block-size 128 --out checkpoints/rizqen-0.1.pt
```

The script automatically uses CUDA when available, otherwise CPU. CPU runs are suitable for code validation and tiny experiments, not large-scale pretraining.

## Generate a sample

```bash
python -m rizqen_ai.training.generate --checkpoint checkpoints/rizqen-0.1.pt --prompt "The future of science"
```

## Model card (initial)

- Architecture: decoder-only Transformer language model.
- Tokenization: UTF-8 bytes, vocabulary size 256.
- Initialization: random; trained from scratch.
- Training objective: next-byte prediction (cross-entropy).
- Intended use: architecture and training-pipeline experiments only.
- Not intended for: production assistance, factual reliance, safety-critical use, or claims of broad language competence.
- Training data: supplied by the operator; provenance must be documented before any serious training.
- Evaluation: training loss is logged; robust benchmark and safety evaluation remain future work.
