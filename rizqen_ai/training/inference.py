"""Loading and sampling from explicitly supplied RIZQEN research checkpoints.

This module imports PyTorch lazily so the lightweight web service can run without
the training dependency when no checkpoint has been configured.
"""
from pathlib import Path


def get_checkpoint_status(checkpoint_path: str | None) -> dict:
    if not checkpoint_path:
        return {
            "available": False,
            "configured": False,
            "stage": "experimental",
            "message": "Set RIZQEN_CHECKPOINT to a trained checkpoint file to enable local inference.",
        }

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        return {
            "available": False,
            "configured": True,
            "stage": "experimental",
            "message": "The configured checkpoint file was not found on this server.",
        }

    return {
        "available": True,
        "configured": True,
        "stage": "experimental",
        "checkpoint_name": path.name,
        "message": "An experimental RIZQEN research checkpoint is available. It is not a production assistant model.",
    }


def generate_from_checkpoint(
    checkpoint_path: str,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
) -> dict:
    """Generate a sample from a checkpoint without implying assistant quality."""
    import torch

    from rizqen_ai.training.model import RizqenLanguageModel
    from rizqen_ai.training.tokenizer import ByteTokenizer

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError("The configured RIZQEN checkpoint file was not found.")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("The checkpoint format is not recognised.")

    config = checkpoint["config"]
    required = {"vocab_size", "block_size", "n_embd", "n_head", "n_layer", "dropout"}
    if set(config) != required:
        raise ValueError("The checkpoint model configuration is incomplete or unsupported.")
    if config["vocab_size"] != 256:
        raise ValueError("This experimental runtime currently supports byte-token checkpoints only.")
    if not (8 <= config["block_size"] <= 4096 and 8 <= config["n_embd"] <= 1024):
        raise ValueError("The checkpoint dimensions are outside the supported safety limits.")
    if not (1 <= config["n_head"] <= 16 and 1 <= config["n_layer"] <= 24):
        raise ValueError("The checkpoint depth or attention-head count is outside supported limits.")
    if config["n_embd"] % config["n_head"]:
        raise ValueError("The checkpoint embedding size is incompatible with its attention heads.")

    model = RizqenLanguageModel(**config)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("The checkpoint does not contain model weights.")
    model.load_state_dict(state, strict=True)
    model.eval()

    tokenizer = ByteTokenizer()
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        raise ValueError("The prompt must contain at least one UTF-8 byte.")
    tokens = torch.tensor([input_ids], dtype=torch.long)
    with torch.no_grad():
        generated = model.generate(tokens, max_new_tokens=max_new_tokens, temperature=temperature)

    output_ids = generated[0].tolist()
    return {
        "text": tokenizer.decode(output_ids),
        "prompt": prompt,
        "generated_tokens": max(0, len(output_ids) - len(input_ids)),
        "stage": "experimental",
        "warning": "This is raw next-byte model output, not a reliable or instruction-tuned assistant response.",
        "training": checkpoint.get("training", {}),
    }
