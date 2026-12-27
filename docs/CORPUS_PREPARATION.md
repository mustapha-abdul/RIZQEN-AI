# Building RIZQEN's first proper training corpus

RIZQEN's own model is currently a small byte-level Transformer initialized from random weights. The next step is to prepare a traceable, high-quality dataset and run controlled experiments. This stage teaches language patterns and broad knowledge; it is not assistant instruction tuning.

## 1. Learning domains

The initial English-first curriculum is defined in ../data/curriculum.json. It covers:

- Language, vocabulary, grammar and reading comprehension
- Mathematics
- Science
- Computing and programming
- History, geography, civics and culture
- Practical knowledge
- Explanatory and reasoning-oriented text

The percentages in the curriculum are planning targets for balancing a future corpus, not a description of data already collected.

## 2. What may enter the corpus

Use only text that is public domain, explicitly licensed for the intended machine-learning use, or covered by written permission. Do not use private chats, personal records, credentials, leaked data, or copyrighted books/articles copied without permission. A webpage being publicly readable does not automatically grant training rights.

Prefer accurate, well-edited educational material over raw volume. Keep source and document provenance. Review attribution, share-alike, non-commercial and other licence conditions before training or commercial use.

## 3. Obtain a small open English candidate subset

The repository includes a streaming importer for PleIAs Common Corpus. Its dataset card describes multilingual text and document-level metadata including identifier, collection, licence, title, creator, language and text. The complete collection is extremely large, so do not download it all. The importer applies document and byte caps and currently keeps only exact public-domain and CC0 licence labels.

Install the optional dependency and fetch a small candidate sample:

    pip install -r requirements-dataset.txt
    python scripts/download_common_corpus_subset.py --max-documents 2000 --max-bytes 50000000 --max-scanned 500000

The output includes common_corpus_en.txt, document_provenance.jsonl, download_manifest.json and sources.json. The generated source manifest is deliberately marked rights_confirmed: false. The importer does not certify legal rights.

## 4. Mandatory human review before training

1. Inspect download_manifest.json and document_provenance.jsonl.
2. Check the dataset terms and retained documents' licence/provenance.
3. Confirm that each retained document is appropriate for the intended training and use.
4. Only after that review, change rights_confirmed to true in the local sources.json.
5. Prepare the corpus:

    python scripts/prepare_corpus.py --manifest data/common-corpus-subset/sources.json --out-dir data/prepared

The preparation script refuses unconfirmed sources. Do not commit large corpora or personal data to Git.

## 5. Train with a held-out validation set

    python -m rizqen_ai.training.train --data data/prepared/train.txt --validation-data data/prepared/validation.txt --steps 100 --batch-size 2 --block-size 64 --eval-interval 20 --device cpu --out checkpoints/rizqen-experiment.pt

CPU is for smoke tests and small experiments. A meaningful model will require much more text, a better subword tokenizer, larger compute, careful training schedules and evaluation. Do not treat a falling next-token loss as proof of conversation ability.

## 6. What comes after corpus preparation

1. Audit source licences, text quality, topic coverage and language balance.
2. Replace byte-level tokenization with a trained subword tokenizer and version it with the model.
3. Run reproducible pretraining experiments and compare held-out loss.
4. Build a separate instruction dataset authored or licensed for this purpose.
5. Fine-tune for assistant behaviour, then evaluate factuality, reasoning, refusal behaviour and robustness.
6. Only connect a checkpoint to the public chat interface after it passes practical evaluation and resource checks.

Never label the current experimental checkpoint a capable assistant. It is a from-scratch research model, and that distinction must remain visible.
