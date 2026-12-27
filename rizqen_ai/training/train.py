import argparse
import random
from pathlib import Path

import torch

from rizqen_ai.training.model import RizqenLanguageModel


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


def main():
    parser = argparse.ArgumentParser(description="Train RIZQEN's small byte-level Transformer from random initialization.")
    parser.add_argument("--data", required=True, help="UTF-8 text corpus you have permission to use")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", default="checkpoints/rizqen-0.1.pt")
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.eval_interval) < 1 or args.block_size < 8:
        parser.error("steps, batch-size and eval-interval must be positive; block-size must be at least 8")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    corpus_path = Path(args.data)
    if not corpus_path.is_file():
        parser.error(f"Corpus not found: {corpus_path}")
    raw = corpus_path.read_bytes()
    if len(raw) < (args.block_size + 2) * 10:
        parser.error("Corpus is too small for separate training and validation batches. Add more licensed UTF-8 text or reduce block-size.")
    if len(raw) < 100_000:
        print("WARNING: This is a tiny corpus for debugging, not useful general-purpose pretraining.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    encoded = torch.tensor(list(raw), dtype=torch.long)
    split_at = int(encoded.numel() * 0.9)
    train_data, val_data = encoded[:split_at], encoded[split_at:]
    model = RizqenLanguageModel(block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"RIZQEN from-scratch experiment | device={device} | bytes={len(raw):,} | train={train_data.numel():,} | validation={val_data.numel():,}")

    model.train()
    metrics = {}
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(model, train_data, val_data, args.batch_size, args.block_size, device)
            print(f"step {step}/{args.steps} | train_loss={metrics['train']:.4f} | validation_loss={metrics['validation']:.4f}")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {"vocab_size": 256, "block_size": args.block_size, "n_embd": 128, "n_head": 4, "n_layer": 4, "dropout": 0.1}
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "training": {"steps": args.steps, "corpus_bytes": len(raw), "train_bytes": train_data.numel(),
                     "validation_bytes": val_data.numel(), "from_scratch": True, "seed": args.seed,
                     "final_train_loss": metrics["train"], "final_validation_loss": metrics["validation"]},
    }, output)
    print(f"Checkpoint saved to {output}")
    print("This checkpoint is an experiment, not a production-ready assistant model.")


if __name__ == "__main__":
    main()
