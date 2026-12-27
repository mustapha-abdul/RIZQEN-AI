import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "prepare_corpus.py"
SPEC = importlib.util.spec_from_file_location("prepare_corpus", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_clean_text_normalizes_unicode_and_spacing():
    assert MODULE.clean_text("ＡＢＣ\r\n\r\nhello   \r\n") == "ABC\n\nhello"


def test_prepare_corpus_deduplicates_and_writes_a_held_out_split(tmp_path):
    paragraphs = [f"This is original educational paragraph number {i} with enough text to be retained in the dataset." for i in range(30)]
    paragraphs.append(paragraphs[0])
    (tmp_path / "source.txt").write_text("\n\n".join(paragraphs), encoding="utf-8")
    manifest = {"sources": [{"path": "source.txt", "name": "Original test corpus", "license": "User-authored test text", "rights_confirmed": True}]}
    manifest_path = tmp_path / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "prepared"
    result = subprocess.run([sys.executable, str(MODULE_PATH), "--manifest", str(manifest_path), "--out-dir", str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metadata = json.loads((output / "prepared_manifest.json").read_text(encoding="utf-8"))
    assert metadata["unique_paragraphs"] == 30
    assert metadata["train_paragraphs"] + metadata["validation_paragraphs"] == 30
    assert (output / "train.txt").is_file()
    assert (output / "validation.txt").is_file()


def test_prepare_corpus_rejects_unconfirmed_rights(tmp_path):
    (tmp_path / "source.txt").write_text("This is a sufficiently long paragraph for the corpus rights test.", encoding="utf-8")
    manifest = {"sources": [{"path": "source.txt", "name": "Unconfirmed", "license": "Unknown", "rights_confirmed": False}]}
    manifest_path = tmp_path / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = subprocess.run([sys.executable, str(MODULE_PATH), "--manifest", str(manifest_path)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Rights not confirmed" in result.stderr
