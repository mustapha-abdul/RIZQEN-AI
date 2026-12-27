# RIZQEN model training — first experiment

This is a small decoder-only Transformer initialized with random weights. It is
an educational/research starting point, **not a ChatGPT-level model** and not
yet an instruction-following assistant.

## 1. Install

Use Python 3.11 or newer in a dedicated virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-training.txt
```

PyTorch installation can vary by operating system and GPU. For NVIDIA GPUs,
follow the official PyTorch installation selector to choose a CUDA-compatible
wheel. CPU mode works for smoke tests but will be slow for meaningful training.

## 2. Prepare a lawful corpus

Put UTF-8 plain text in a local file such as `data/english_corpus.txt`.
Only use text that RIZQEN has permission to train on: public-domain works,
appropriately licensed datasets, or content for which we have explicit rights.
Keep source names, licences, versions and download dates in a separate manifest.
Do not commit large datasets or private/personal information to GitHub.

## 3. Run a smoke test

```bash
python -m rizqen_ai.training.train --data data/english_corpus.txt --steps 10 --batch-size 2 --block-size 64 --eval-interval 5 --out checkpoints/smoke-test.pt
```

Then run a longer experiment only after confirming that the corpus is suitable
and the hardware can handle it:

```bash
python -m rizqen_ai.training.train --data data/english_corpus.txt --steps 5000 --batch-size 16 --block-size 128 --out checkpoints/rizqen-0.1.pt
```

The trainer automatically uses CUDA when available, otherwise CPU. Use
`--device cpu` or `--device cuda` to select explicitly.

## 4. What this prototype learns

The model predicts the next UTF-8 byte. Training loss measures next-byte
prediction on held-out text. Lower validation loss is evidence of learning the
corpus distribution, not proof of factual knowledge, reasoning, safety or
assistant quality.

The current byte tokenizer is deliberately simple. A production language model
will need a well-designed subword tokenizer, much larger and carefully governed
datasets, extensive compute, checkpoint/resume support, distributed training,
deduplication, evaluations, safety work and instruction tuning.

## 5. Checkpoint and next milestones

The output checkpoint contains model weights, configuration and basic training
metrics. Keep checkpoints private until reviewed; do not commit large weights
to this source repository. Next work: checkpoint resume, tokenizer training,
data quality pipeline, benchmark suite, instruction data and inference serving.

Never present a model as RIZQEN-trained unless the training run, dataset
provenance, checkpoint and evaluation results are recorded and reproducible.
