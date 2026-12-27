# Building RIZQEN's first proper training corpus

RIZQEN's own model is currently a small byte-level Transformer initialized from random weights. The next stage is not to claim it is intelligent; it is to prepare a traceable, high-quality dataset and run controlled experiments.

## 1. What may enter the corpus

Use only text that is public domain, explicitly licensed for machine-learning training, or covered by written permission. Do not use private chats, personal records, credentials, leaked data, or copyrighted books/articles copied without permission. A webpage being publicly readable does not automatically grant training rights.

Start with clean English material across varied topics: general language, educational explanations, science, mathematics, history, and carefully authored question-and-answer examples. Keep factual sources and licences in the manifest. Avoid mixing low-quality scraped text into the corpus just to increase its size.

## 2. Prepare local files

Copy the permitted UTF-8 text files into a folder beside your manifest. Copy `data/sources.example.json` to `data/sources.json`, update each source path/name/licence, and set `rights_confirmed` to `true` only after checking the rights.

Run:

```bash
python scripts/prepare_corpus.py --manifest data/sources.json --out-dir data/prepared
```

The script normalizes Unicode and line endings, removes exact duplicate paragraphs, creates a deterministic paragraph-level validation holdout, and writes a provenance manifest with SHA-256 hashes. It does not download data or decide whether a licence is legally sufficient; the operator must verify that.

## 3. Train with a held-out validation set

```bash
python -m rizqen_ai.training.train --data data/prepared/train.txt --validation-data data/prepared/validation.txt --steps 100 --batch-size 2 --block-size 64 --eval-interval 20 --device cpu --out checkpoints/rizqen-experiment.pt
```

CPU is for smoke tests and small experiments. A meaningful model will require much more text, a better subword tokenizer, larger compute, careful training schedules, and evaluation. Do not treat a falling next-byte loss as proof of conversation ability.

## 4. What comes after corpus preparation

1. Audit the source licences, text quality, topic coverage, and language balance.
2. Replace byte-level tokenization with a trained subword tokenizer and version it with the model.
3. Run reproducible pretraining experiments and compare held-out loss.
4. Build a separate instruction dataset authored or licensed for this purpose.
5. Fine-tune for assistant behaviour, then evaluate factuality, reasoning, refusal behaviour, and robustness.
6. Only connect a checkpoint to the public chat interface after it passes practical evaluation and resource checks.

Never label the current experimental checkpoint a capable assistant. It is a from-scratch research model, and that distinction must remain visible.
