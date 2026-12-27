# RIZQEN language and knowledge curriculum

This stage prepares the material from which RIZQEN's base model can learn language patterns and broad knowledge. It is **not** the assistant instruction-tuning stage.

## Learning domains

The initial English-first curriculum is recorded in [../data/curriculum.json](../data/curriculum.json):

- Language and reading comprehension
- Mathematics
- Science
- Computing and programming
- History, geography, civics and culture
- Practical knowledge
- Explanatory and reasoning-oriented text

The target shares are planning targets for corpus balancing, not claims about the current dataset.

## First candidate source: PleIAs Common Corpus

The repository contains a streaming importer for [PleIAs Common Corpus](https://huggingface.co/datasets/PleIAs/common_corpus). Its dataset card describes multilingual text and document-level metadata including identifier, collection, licence, title, creator, language and text. The full collection is extremely large, so RIZQEN's importer applies strict document and byte caps.

Install the optional dependency and fetch a small candidate sample:

```bash
pip install -r requirements-dataset.txt
python scripts/download_common_corpus_subset.py --max-documents 2000 --max-bytes 50000000 --max-scanned 500000
```

The output includes:
- `common_corpus_en.txt`: candidate text only
- `document_provenance.jsonl`: document-level source and licence metadata
- `download_manifest.json`: retrieval limits, counts and hashes
- `sources.json`: a source manifest deliberately marked `rights_confirmed: false`

The importer currently keeps only exact public-domain and CC0 licence labels. This is a conservative filter, not a legal determination. The dataset card says documents carry individual licensing information; review those records and applicable terms before approving any data, especially for commercial training. See the [dataset card](https://huggingface.co/datasets/PleIAs/common_corpus) for scope and field descriptions.

## Mandatory human review before training

1. Inspect `download_manifest.json` and `document_provenance.jsonl`.
2. Check the source terms and retained documents' licence/provenance.
3. Confirm that each retained document is appropriate for the intended training and use.
4. Only after that review, change `rights_confirmed` to `true` in the local `sources.json`.
5. Run corpus preparation:

```bash
python scripts/prepare_corpus.py --manifest data/common-corpus-subset/sources.json --out-dir data/prepared
```

The preparation script refuses unconfirmed sources. Do not commit large corpora or personal data to Git.

## What this stage can and cannot teach

Next-token pretraining can help the model learn spelling, syntax, word relationships, styles and domain patterns. It does not automatically produce a dependable chatbot, current factual knowledge, or step-by-step reasoning. A separate instruction dataset, fine-tuning stage, retrieval/evaluation strategy and robust benchmarks will be needed later.

Never describe a candidate download as approved training data, or a falling training loss as proof of intelligence.
