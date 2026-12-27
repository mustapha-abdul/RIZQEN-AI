#!/usr/bin/env python3
"""Stream a small English candidate subset from PleIAs Common Corpus.

This importer is deliberately conservative: it retains only public-domain and
CC0 labels. It does NOT certify legal rights. Every downloaded source remains
unapproved until a human reviews the dataset card, document metadata and
attribution/usage conditions.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset

# Keep the first RIZQEN corpus conservative. Do not silently treat attribution
# or other free licences as equivalent to public domain/CC0.
ALLOWED_LICENSES = {
    "public domain", "public-domain", "public_domain", "pd",
    "cc0", "cc0 1.0", "cc0-1.0", "cc0 1.0 universal",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm(value) -> str:
    return re.sub(r"\\s+", " ", str(value or "")).strip().lower()


def main():
    parser = argparse.ArgumentParser(
        description="Download a capped English candidate subset; human rights review is still required."
    )
    parser.add_argument("--out-dir", default="data/common-corpus-subset")
    parser.add_argument("--max-documents", type=int, default=2000)
    parser.add_argument("--max-bytes", type=int, default=50_000_000)
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--max-scanned", type=int, default=500000, help="Maximum rows inspected before stopping")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_documents, args.max_bytes, args.shuffle_buffer, args.max_scanned) < 1:
        parser.error("limits must be positive")

    dataset = load_dataset("PleIAs/common_corpus", split="train", streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text_path = out_dir / "common_corpus_en.txt"
    provenance_path = out_dir / "document_provenance.jsonl"
    seen = set()
    total_bytes = 0
    accepted = 0
    scanned = 0
    skipped = {"language": 0, "license": 0, "empty_or_duplicate": 0, "oversize": 0}
    with text_path.open("w", encoding="utf-8", newline="\\n") as text_out, provenance_path.open("w", encoding="utf-8") as meta_out:
        for row in dataset:
            scanned += 1
            if scanned > args.max_scanned:
                break
            language = norm(row.get("language"))
            if language not in {"en", "eng", "english"}:
                skipped["language"] += 1
                continue
            license_label = norm(row.get("license"))
            if license_label not in ALLOWED_LICENSES:
                skipped["license"] += 1
                continue
            text = str(row.get("text") or "").strip()
            encoded = text.encode("utf-8")
            if len(encoded) < 200:
                skipped["empty_or_duplicate"] += 1
                continue
            if len(encoded) > 200_000:
                skipped["oversize"] += 1
                continue
            digest = sha256(encoded)
            if digest in seen:
                skipped["empty_or_duplicate"] += 1
                continue
            if accepted >= args.max_documents or total_bytes + len(encoded) > args.max_bytes:
                break
            seen.add(digest)
            text_out.write(text.replace("\\r\\n", "\\n").replace("\\r", "\\n") + "\\n\\n")
            record = {
                "identifier": row.get("identifier"),
                "title": row.get("title"),
                "creator": row.get("creator"),
                "collection": row.get("collection"),
                "language": row.get("language"),
                "license": row.get("license"),
                "text_sha256": digest,
                "text_bytes": len(encoded),
                "rights_review_status": "pending_human_review",
            }
            meta_out.write(json.dumps(record, ensure_ascii=False) + "\\n")
            total_bytes += len(encoded)
            accepted += 1

    summary = {
        "dataset": "PleIAs/common_corpus",
        "dataset_card": "https://huggingface.co/datasets/PleIAs/common_corpus",
        "streaming": True,
        "language_filter": ["en", "eng", "english"],
        "allowed_license_labels": sorted(ALLOWED_LICENSES),
        "max_documents": args.max_documents,
        "max_bytes": args.max_bytes,
        "max_scanned": args.max_scanned,
        "rows_scanned": scanned,
        "accepted_candidate_documents": accepted,
        "accepted_text_bytes": total_bytes,
        "skipped": skipped,
        "text_file": text_path.name,
        "provenance_file": provenance_path.name,
        "text_sha256": sha256(text_path.read_bytes()),
        "rights_review_required": True,
        "warning": (
            "These are candidate documents, not legally approved training data. "
            "Review the dataset terms and every retained document's licence, provenance "
            "and attribution requirements before use, especially commercial use."
        ),
    }
    (out_dir / "download_manifest.json").write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
    # Intentionally false: prepare_corpus.py will refuse this source until a
    # human has reviewed the retained documents and explicitly approves it.
    source_manifest = {
        "sources": [{
            "path": text_path.name,
            "name": "PleIAs Common Corpus English candidate subset",
            "license": "Per-document public-domain/CC0 candidates; see document_provenance.jsonl",
            "rights_confirmed": False,
            "review_required": True,
        }]
    }
    (out_dir / "sources.json").write_text(json.dumps(source_manifest, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
