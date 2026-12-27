import argparse

import torch

from rizqen_ai.training.model import RizqenLanguageModel


def main():
    parser = argparse.ArgumentParser(description="Generate bytes from a trained RIZQEN research checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="RIZQEN AI")
    parser.add_argument("--tokens", type=int, default=200)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = RizqenLanguageModel(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    prompt = torch.tensor(list(args.prompt.encode("utf-8")), dtype=torch.long, device=device)[None, :]
    generated = model.generate(prompt, max_new_tokens=args.tokens)
    print(generated[0].cpu().tolist())
    print(bytes(generated[0].cpu().tolist()).decode("utf-8", errors="replace"))


if __
main__":
    main()
