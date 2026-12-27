import argparse
from pathlib import Path

import torch

from rizqen_ai.training.model import RizqenLanguageModel


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    if len(data) <= block_size + 1:
        raise ValueError(f"Training file needs more than {block_size + 1} bytes.")
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser(description="Train the RIZQEN byte-level Transformer from scratch.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--out", default="checkpoints/rizqen-0.1.pt")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.block_size < 8:
        parser.error("steps and batch-size must be positive; block-size must be at least 8")

    path = Path(args.data)
    if not path.is_file():
        parser.error(f"Training file not found: {path}. Provide a UTF-8 text corpus you have rights to use.")
    raw = path.read_bytes()
    if len(raw) < args.block_size + 2:
        parser.error("Training corpus is too small for this block size.")

    # UTF-8 bytes are token IDs 0..255; this keeps the prototype dependency-light.
    data = torch.tensor(list(raw), dtype=torch.long)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RizqenLanguageModel(block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"Training from random initialization on {device}; corpus={len(raw):,} bytes")

    model.train()
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} | loss {loss.item():.4f}")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"vocab_size": 256, "block_size": args.block_size, "n_embd": 128, "n_head": 4, "n_layer": 4, "dropout": 0.1},
        "training": {"steps": args.steps, "corpus_bytes": len(raw), "from_scratch": True},
    }, output)
    print(f"Saved checkpoint: {output}")


if __name__ == "__main__":
    main()
