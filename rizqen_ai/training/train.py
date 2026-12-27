import argparse
import hashlib
import random
from pathlib import Path

import torch

from rizqen_ai.training.model import RizqenLanguageModel
from rizqen_ai.training.tokenizer import ByteTokenizer


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    if data.numel() <= block_size + 1:
        raise ValueError(f"Corpus needs more than {block_size + 1} bytes.")
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device, batches=10):
    model.eval()
    result = {}
    for name, split in (("train", train_data), ("validation", val_data)):
        losses = []
        for _ in range(batches):
            xb, yb = get_batch(split, batch_size, block_size, device)
            _, loss = model(xb, yb)
            losses.append(loss.item())
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def save_checkpoint(path, model, optimizer, config, training):
    """Save enough state to continue an experiment rather than restart it."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "training": training,
    }, output)
    return output


def load_checkpoint(path, model, optimizer, device):
    """Restore model and optimizer state; return the saved experiment metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("config") != model_config(model):
        raise ValueError("Checkpoint model configuration does not match the requested model.")
    model.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("training", {})


def model_config(model):
    return {
        "vocab_size": model.token_embedding.num_embeddings,
        "block_size": model.block_size,
        "n_embd": model.token_embedding.embedding_dim,
        "n_head": model.blocks[0].attention.attn.num_heads,
        "n_layer": len(model.blocks),
        "dropout": model.blocks[0].attention.dropout.p,
    }


def main():
    parser = argparse.ArgumentParser(description="Train RIZQEN's byte-level Transformer from random initialization.")
    parser.add_argument("--data", required=True, help="UTF-8 training text corpus you have permission to use")
    parser.add_argument("--validation-data", help="Optional separate UTF-8 validation corpus; recommended for prepared datasets")
    parser.add_argument("--steps", type=int, default=1000, help="Number of additional training steps for this run")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", default="checkpoints/rizqen-0.1.pt")
    parser.add_argument("--resume", help="Resume model and optimizer from an existing checkpoint")
    parser.add_argument("--sample-prompt", default="RIZQEN", help="Prompt used for the post-training sample")
    parser.add_argument("--sample-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.eval_interval) < 1 or args.block_size < 8:
        parser.error("steps, batch-size and eval-interval must be positive; block-size must be at least 8")
    if args.sample_tokens < 0 or args.temperature <= 0:
        parser.error("sample-tokens must be non-negative and temperature must be greater than zero")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    corpus_path = Path(args.data)
    if not corpus_path.is_file():
        parser.error(f"Corpus not found: {corpus_path}")
    raw = corpus_path.read_bytes()
    validation_path = Path(args.validation_data) if args.validation_data else None
    if validation_path and not validation_path.is_file():
        parser.error(f"Validation corpus not found: {validation_path}")
    validation_raw = validation_path.read_bytes() if validation_path else b""
    if len(raw) < (args.block_size + 2) * 10:
        parser.error("Corpus is too small for separate training and validation batches. Add more licensed UTF-8 text or reduce block-size.")
    if len(raw) < 100_000:
        print("WARNING: This is a tiny corpus for debugging, not useful general-purpose pretraining.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    encoded = torch.tensor(list(raw), dtype=torch.long)
    if validation_path:
        if len(validation_raw) <= args.block_size + 1:
            parser.error("Validation corpus must contain more than block-size + 1 bytes.")
        train_data = encoded
        val_data = torch.tensor(list(validation_raw), dtype=torch.long)
    else:
        split_at = int(encoded.numel() * 0.9)
        train_data, val_data = encoded[:split_at], encoded[split_at:]
    config = {"vocab_size": 256, "block_size": args.block_size, "n_embd": 128, "n_head": 4, "n_layer": 4, "dropout": 0.1}
    model = RizqenLanguageModel(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    previous_training = {}
    if args.resume:
        previous_training = load_checkpoint(args.resume, model, optimizer, device)
        print(f"Resumed checkpoint: {args.resume} (previous steps={previous_training.get('total_steps', previous_training.get('steps', 0))})")

    corpus_hash = hashlib.sha256(raw + b"\\0" + validation_raw).hexdigest()
    previous_hash = previous_training.get("corpus_sha256")
    if previous_hash and previous_hash != corpus_hash:
        parser.error("The corpus SHA-256 differs from the checkpoint. Use the original corpus to resume, or start a new experiment without --resume.")
    print(f"RIZQEN training | device={device} | corpus_bytes={len(raw):,} | sha256={corpus_hash}")
    print(f"Train bytes={train_data.numel():,} | validation bytes={val_data.numel():,} | separate_validation_file={bool(validation_path)} | additional_steps={args.steps}")

    model.train()
    metrics = estimate_loss(model, train_data, val_data, args.batch_size, args.block_size, device)
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(model, train_data, val_data, args.batch_size, args.block_size, device)
            total_steps = int(previous_training.get("total_steps", previous_training.get("steps", 0))) + step
            print(f"run_step={step}/{args.steps} | total_steps={total_steps} | train_loss={metrics['train']:.4f} | validation_loss={metrics['validation']:.4f}")

    total_steps = int(previous_training.get("total_steps", previous_training.get("steps", 0))) + args.steps
    training = {
        "steps_this_run": args.steps,
        "total_steps": total_steps,
        "corpus_bytes": len(raw),
        "validation_corpus_bytes": len(validation_raw) if validation_path else 0,
        "separate_validation_file": bool(validation_path),
        "corpus_sha256": corpus_hash,
        "train_bytes": train_data.numel(),
        "validation_bytes": val_data.numel(),
        "from_scratch": not bool(args.resume) and bool(previous_training.get("from_scratch", True)),
        "resumed_from": str(args.resume) if args.resume else previous_training.get("resumed_from"),
        "seed": args.seed,
        "final_train_loss": metrics["train"],
        "final_validation_loss": metrics["validation"],
        "device": str(device),
    }
    output = save_checkpoint(args.out, model, optimizer, config, training)
    print(f"Checkpoint saved to {output}")

    if args.sample_tokens:
        tokenizer = ByteTokenizer()
        prompt = torch.tensor([tokenizer.encode(args.sample_prompt)], dtype=torch.long, device=device)
        model.eval()
        generated = model.generate(prompt, max_new_tokens=args.sample_tokens, temperature=args.temperature)
        print("\n--- Experimental sample (not an assistant response) ---")
        print(tokenizer.decode(generated[0].tolist()))
        print("--- End sample ---")
    print("This checkpoint is a research experiment, not a production-ready assistant model.")


if __name__ == "__main__":
    main()
