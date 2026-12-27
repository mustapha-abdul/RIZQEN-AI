"""Minimal byte tokenizer for the first RIZQEN research prototype.

Each UTF-8 byte maps directly to token ID 0..255. This is robust and reversible,
but inefficient compared with a trained BPE or Unigram tokenizer.
"""


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids) -> str:
        return bytes(int(token_id) for token_id in token_ids).decode("utf-8", errors="replace")
