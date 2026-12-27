#!/usr/bin/env python3
"""Prepare a reproducible, provenance-tracked RIZQEN text corpus.

This tool never downloads data. It processes only local files listed in a
JSON manifest, and requires an explicit rights confirmation for every source.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Prepare a licensed RIZQEN text corpus from local files.")
    parser.add_argument("--manifest", required=True, help="JSON file containing a sources array")
    parser.add_argument("--out-dir", default="data/prepared")
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    args = parser.parse_args()
    if not 0.01 <= args.validation_fraction <= 0.2:
        parser.error("validation-fraction must be between 0.01 and 0.2")

    manifest_path = Path(args.manifest).resolve()
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = spec.get("sources")
    if not isinstance(sources, list) or not sources:
        parser.error("Manifest must contain a non-empty sources array.")

    paragraphs = []
    seen = set()
    source_records = []
    for item in sources:
        if not isinstance(item, dict):
            parser.error("Each source entry must be an object.")
        required = ("path", "name", "license", "rights_confirmed")
        if any(key not in item or item[key] in (None, "") for key in ("path", "name", "license")) or "rights_confirmed" not in item:
            parser.error("Every source needs path, name, license and an explicit rights_confirmed value.")
        if item["rights_confirmed"] is not True:
            parser.error("Rights not confirmed for source: " + str(item.get("name")))
        source_path = (manifest_path.parent / item["path"]).resolve()
        try:
            source_path.relative_to(manifest_path.parent)
        except ValueError:
            parser.error("Source paths must stay inside the manifest directory.")
        if not source_path.is_file():
            parser.error("Source file not found: " + str(source_path))
        raw = source_path.read_bytes()
        try:
            text = clean_text(raw.decode("utf-8"))
        except UnicodeDecodeError:
            parser.error("Source must be valid UTF-8: " + str(source_path))
        count_before = len(paragraphs)
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if len(paragraph) < 40:
                continue
            digest = sha256(paragraph.encode("utf-8"))
            if digest not in seen:
                seen.add(digest)
                paragraphs.append(paragraph)
        source_records.append({
            "name": item["name"], "relative_path": item["path"],
            "license_or_permission": item["license"],
            "source_sha256": sha256(raw), "source_bytes": len(raw),
            "unique_paragraphs_added": len(paragraphs) - count_before,
        })

    if len(paragraphs) < 20:
        parser.error("Only " + str(len(paragraphs)) + " unique paragraphs found; add more quality text before preparing a training run.")
    # Deterministic split at paragraph boundaries; source order is preserved.
    validation_count = max(1, int(len(paragraphs) * args.validation_fraction))
    train_paragraphs = paragraphs[:-validation_count]
    validation_paragraphs = paragraphs[-validation_count:]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bytes = ("\n\n".join(train_paragraphs) + "\n").encode("utf-8")
    validation_bytes = ("\n\n".join(validation_paragraphs) + "\n").encode("utf-8")
    (out_dir / "train.txt").write_bytes(train_bytes)
    (out_dir / "validation.txt").write_bytes(validation_bytes)
    prepared = {
        "format_version": 1, "normalization": "Unicode NFKC; newline normalization; trim trailing whitespace",
        "deduplication": "exact normalized paragraph SHA-256",
        "split_method": "deterministic paragraph-boundary holdout; source order preserved",
        "validation_fraction_requested": args.validation_fraction,
        "sources": source_records,
        "unique_paragraphs": len(paragraphs),
        "train_paragraphs": len(train_paragraphs), "validation_paragraphs": len(validation_paragraphs),
        "train_bytes": len(train_bytes), "validation_bytes": len(validation_bytes),
        "train_sha256": sha256(train_bytes), "validation_sha256": sha256(validation_bytes),
        "warning": "A clean corpus is not proof of model quality. Review source licences, quality, language balance and benchmark performance.",
    }
    (out_dir / "prepared_manifest.json").write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: prepared[key] for key in ("unique_paragraphs", "train_paragraphs", "validation_paragraphs", "train_bytes", "validation_bytes", "train_sha256", "validation_sha256")}, indent=2))
    print("Prepared corpus files in " + str(out_dir.resolve()))


if __name__ == "__main__":
    main()
