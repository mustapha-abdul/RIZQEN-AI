# Building RIZQEN's first proper training corpus

RIZQEN's own model is currently a small byte-level Transformer initialized from random weights. The next stage is not to claim it is intelligent; it is to prepare a traceable, high-quality dataset and run controlled experiments.

## 1. What may enter the corpus

Use only text that is public domain, explicitly licensed for machine-learning training, or covered by written permission. Do not use private chats, personal records, credentials, leaked data, or copyrighted books/articles copied without permission. A webpage being publicly readable does not automatically grant training rights.

Start with clean English material across varied topics: general language, educational explanations, science, mathematics, history, and carefully authored question-and-answer examples. Keep factual sources and licences in the manifest. Avoid mixing low-quality scraped text into the corpus just to increase its size.

## 2. Obtain a small open English starter subset

The repository includes a streaming importer for [PleIAs Common Corpus](https://huggingface.co/datasets/PleIAs/common_corpus). Its dataset card describes English text and document-level fields for language, licence, creator, collection and source identifier. The complete collection is multi-terabyte, so do not download it all. The importer caps the starter subset and retains only exact licence labels on its allowlist; it also saves per-document provenance. Review the dataset card and each retained licence/attribution requirement before commercial use.

Install the optional dependency and download a small starter subset:

```bash
pip install -r requirements-dataset.txt
python scripts/download_common_corpus_subset.py --max-documents 2000 --max-bytes 50000000 --max-scanned 500000
```

The output includes `common_corpus_en.txt`, `document_provenance.jsonl`, `download_manifest.json`, and `sources.json`. This is a small experiment corpus, not enough to train a capable assistant.

## 3. Prepare and split the corpus

The importer creates `sources.json` with the licence-filtering record. For any manually supplied source, copy `data/sources.example.json`, update its path/name/licence, and set `rights_confirmed` to `true` only after checking the rights.

Run:

```bash
python scripts/prepare_corpus.py --manifest data/common-corpus-subset/sources.json --out-dir data/prepared
```

The script normalizes Unicode and line endings, removes exact duplicate paragraphs, creates a deterministic paragraph-level validation holdout, and writes a provenance manifest with SHA-256 hashes. It does not download data or decide whether a licence is legally sufficient; the operator must verify that.

## 4. Train with a held-out validation set

```bash
python -m rizqen_ai.training.train --data data/prepared/train.txt --validation-data data/prepared/validation.txt --steps 100 --batch-size 2 --block-size 64 --eval-interval 20 --device cpu --out checkpoints/rizqen-experiment.pt
```

CPU is for smoke tests and small experiments. A meaningful model will require much more text, a better subword tokenizer, larger compute, careful training schedules, and evaluation. Do not treat a falling next-byte loss as proof of conversation ability.

## 5. What comes after corpus preparation

1. Audit the source licences, text quality, topic coverage, and language balance.
2. Replace byte-level tokenization with a trained subword tokenizer and version it with the model.
3. Run reproducible pretraining experiments and compare held-out loss.
4. Build a separate instruction dataset authored or licensed for this purpose.
5. Fine-tune for assistant behaviour, then evaluate factuality, reasoning, refusal behaviour, and robustness.
6. Only connect a checkpoint to the public chat interface after it passes practical evaluation and resource checks.

Never label the current experimental checkpoint a capable assistant. It is a from-scratch research model, and that distinction must remain visible.
