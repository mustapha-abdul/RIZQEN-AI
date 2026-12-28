#!/usr/bin/env python3
"""Convert a trained PyTorch RIZQEN checkpoint to lightweight NumPy files."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def export_checkpoint(source: str | Path, output: str | Path) -> tuple[Path, Path]:
    source = Path(source)
    output = Path(output)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("Unrecognised RIZQEN training checkpoint.")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint has no model_state_dict.")
    arrays = {
        key: value.detach().cpu().numpy().astype(np.float32)
        for key, value in state.items()
        if not key.endswith("causal_mask")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    actual_output = output if output.suffix == ".npz" else output.with_suffix(output.suffix + ".npz")
    digest = hashlib.sha256(actual_output.read_bytes()).hexdigest()
    metadata_path = actual_output.with_suffix(".json")
    metadata = {
        "format_version": 1,
        "config": checkpoint["config"],
        "training": checkpoint.get("training", {}),
        "weights_sha256": digest,
        "source_checkpoint": source.name,
        "runtime": "NumPy CPU inference; PyTorch is not required on the web server",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"weights": str(actual_output), "metadata": str(metadata_path),
                      "weights_sha256": digest, "training": metadata["training"]}, indent=2))
    return actual_output, metadata_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="checkpoints/rizqen-foundation.npz")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
