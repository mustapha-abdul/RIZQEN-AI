"""Lightweight NumPy inference for exported RIZQEN byte-level checkpoints.

The Render API can load this format without installing PyTorch. It is still a
raw next-byte research model, not an instruction-tuned conversational assistant.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    return x @ weight.T + (bias if bias is not None else 0.0)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + eps) * weight + bias


class NumpyRizqenModel:
    def __init__(self, weights_path: str | Path, metadata_path: str | Path | None = None):
        self.weights_path = Path(weights_path)
        self.metadata_path = Path(metadata_path) if metadata_path else self.weights_path.with_suffix(".json")
        if not self.weights_path.is_file() or not self.metadata_path.is_file():
            raise FileNotFoundError("RIZQEN NumPy weights or metadata file is missing.")
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("format_version") != 1:
            raise ValueError("Unsupported RIZQEN NumPy checkpoint format.")
        self.config = self.metadata.get("config")
        required = {"vocab_size", "block_size", "n_embd", "n_head", "n_layer", "dropout"}
        if not isinstance(self.config, dict) or set(self.config) != required:
            raise ValueError("RIZQEN checkpoint configuration is incomplete.")
        if self.config["vocab_size"] != 256:
            raise ValueError("Only byte-level RIZQEN checkpoints are supported.")
        if not (8 <= self.config["block_size"] <= 4096 and 8 <= self.config["n_embd"] <= 1024):
            raise ValueError("Checkpoint dimensions exceed supported limits.")
        if not (1 <= self.config["n_head"] <= 16 and 1 <= self.config["n_layer"] <= 24):
            raise ValueError("Checkpoint depth exceeds supported limits.")
        if self.config["n_embd"] % self.config["n_head"]:
            raise ValueError("Embedding size must be divisible by the attention head count.")
        with np.load(self.weights_path, allow_pickle=False) as archive:
            self.weights = {key: archive[key].astype(np.float32, copy=True) for key in archive.files}
        self._validate_weights()

    def _validate_weights(self) -> None:
        required = [
            "token_embedding.weight", "position_embedding.weight",
            "final_norm.weight", "final_norm.bias", "lm_head.weight",
        ]
        for i in range(self.config["n_layer"]):
            prefix = f"blocks.{i}."
            required.extend([
                prefix + "ln1.weight", prefix + "ln1.bias",
                prefix + "attention.attn.in_proj_weight", prefix + "attention.attn.in_proj_bias",
                prefix + "attention.attn.out_proj.weight", prefix + "attention.attn.out_proj.bias",
                prefix + "ln2.weight", prefix + "ln2.bias",
                prefix + "mlp.0.weight", prefix + "mlp.0.bias",
                prefix + "mlp.2.weight", prefix + "mlp.2.bias",
            ])
        missing = [key for key in required if key not in self.weights]
        if missing:
            raise ValueError("Checkpoint is missing model weights: " + ", ".join(missing[:5]))

    def forward(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("Input token IDs must be a non-empty one-dimensional sequence.")
        if ids.size > self.config["block_size"]:
            raise ValueError("Input exceeds the model context length.")
        if np.any(ids < 0) or np.any(ids >= self.config["vocab_size"]):
            raise ValueError("Input contains token IDs outside the vocabulary.")

        x = self.weights["token_embedding.weight"][ids]
        x = x + self.weights["position_embedding.weight"][np.arange(ids.size)]
        embd = self.config["n_embd"]
        heads = self.config["n_head"]
        head_dim = embd // heads
        length = ids.size
        causal_mask = np.triu(np.ones((length, length), dtype=bool), k=1)

        for i in range(self.config["n_layer"]):
            prefix = f"blocks.{i}."
            z = _layer_norm(x, self.weights[prefix + "ln1.weight"], self.weights[prefix + "ln1.bias"])
            qkv = _linear(z, self.weights[prefix + "attention.attn.in_proj_weight"],
                          self.weights[prefix + "attention.attn.in_proj_bias"])
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(length, heads, head_dim).transpose(1, 0, 2)
            k = k.reshape(length, heads, head_dim).transpose(1, 0, 2)
            v = v.reshape(length, heads, head_dim).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(head_dim)
            scores[:, causal_mask] = -1e9
            scores -= scores.max(axis=-1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            attended = (probabilities @ v).transpose(1, 0, 2).reshape(length, embd)
            x = x + _linear(attended, self.weights[prefix + "attention.attn.out_proj.weight"],
                            self.weights[prefix + "attention.attn.out_proj.bias"])

            z = _layer_norm(x, self.weights[prefix + "ln2.weight"], self.weights[prefix + "ln2.bias"])
            hidden = _linear(z, self.weights[prefix + "mlp.0.weight"], self.weights[prefix + "mlp.0.bias"])
            # Fast tanh approximation to GELU; sufficient for lightweight inference.
            hidden = 0.5 * hidden * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) *
                                                    (hidden + 0.044715 * hidden ** 3)))
            x = x + _linear(hidden, self.weights[prefix + "mlp.2.weight"],
                            self.weights[prefix + "mlp.2.bias"])

        x = _layer_norm(x, self.weights["final_norm.weight"], self.weights["final_norm.bias"])
        return _linear(x, self.weights["lm_head.weight"])

    def generate(self, prompt: str, max_new_tokens: int = 80, temperature: float = 0.8,
                 seed: int | None = None) -> dict:
        if not prompt:
            raise ValueError("Prompt must not be empty.")
        if not 1 <= max_new_tokens <= 256 or not 0.05 <= temperature <= 2.0:
            raise ValueError("Generation settings are outside supported limits.")
        token_ids = list(prompt.encode("utf-8"))
        if len(token_ids) > self.config["block_size"]:
            token_ids = token_ids[-self.config["block_size"]:]
        rng = np.random.default_rng(seed)
        original_length = len(token_ids)
        for _ in range(max_new_tokens):
            context = token_ids[-self.config["block_size"]:]
            logits = self.forward(context)[-1] / temperature
            logits = logits - np.max(logits)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum()
            token_ids.append(int(rng.choice(self.config["vocab_size"], p=probabilities)))
        continuation = bytes(token_ids[original_length:]).decode("utf-8", errors="replace")
        return {
            "text": continuation,
            "prompt": prompt,
            "generated_tokens": max_new_tokens,
            "stage": "experimental",
            "warning": "Raw next-byte output from an early foundation checkpoint. It is not instruction-tuned and is not a reliable assistant answer.",
            "training": self.metadata.get("training", {}),
        }


def get_numpy_checkpoint_status(checkpoint_path: str | None) -> dict:
    if not checkpoint_path:
        return {"available": False, "configured": False, "stage": "experimental",
                "message": "No exported RIZQEN NumPy checkpoint is configured."}
    path = Path(checkpoint_path).expanduser()
    metadata = path.with_suffix(".json")
    if not path.is_file() or not metadata.is_file():
        return {"available": False, "configured": True, "stage": "experimental",
                "message": "The exported RIZQEN weights or metadata file is missing."}
    return {"available": True, "configured": True, "stage": "experimental",
            "checkpoint_name": path.name,
            "message": "An experimental RIZQEN foundation checkpoint is available; it is not a production assistant."}
