import json
import importlib.util
from pathlib import Path

import numpy as np
import torch

from rizqen_ai.numpy_inference import NumpyRizqenModel
from rizqen_ai.training.model import RizqenLanguageModel

ROOT = Path(__file__).resolve().parents[1]
EXPORT_PATH = ROOT / "scripts" / "export_numpy_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("export_numpy_checkpoint", EXPORT_PATH)
EXPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORTER)


def test_numpy_export_matches_pytorch_logits(tmp_path):
    torch.manual_seed(7)
    config = {"vocab_size": 256, "block_size": 32, "n_embd": 32, "n_head": 4, "n_layer": 2, "dropout": 0.0}
    model = RizqenLanguageModel(**config).eval()
    checkpoint = tmp_path / "test.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": config, "training": {"total_steps": 1}}, checkpoint)
    weights, metadata = EXPORTER.export_checkpoint(checkpoint, tmp_path / "test.npz")
    local = NumpyRizqenModel(weights, metadata)
    ids = [1, 2, 3, 4, 5, 6]
    with torch.no_grad():
        expected = model(torch.tensor([ids], dtype=torch.long))[0].numpy()[0]
    actual = local.forward(ids)
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-3)


def test_numpy_generation_returns_only_continuation(tmp_path):
    torch.manual_seed(11)
    config = {"vocab_size": 256, "block_size": 32, "n_embd": 32, "n_head": 4, "n_layer": 1, "dropout": 0.0}
    model = RizqenLanguageModel(**config).eval()
    checkpoint = tmp_path / "test.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": config, "training": {}}, checkpoint)
    weights, metadata = EXPORTER.export_checkpoint(checkpoint, tmp_path / "test.npz")
    local = NumpyRizqenModel(weights, metadata)
    result = local.generate("RIZQEN", max_new_tokens=5)
    assert result["prompt"] == "RIZQEN"
    assert result["generated_tokens"] == 5
    assert isinstance(result["text"], str)
    assert result["stage"] == "experimental"
