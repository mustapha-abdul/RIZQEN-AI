import pytest
import torch

from rizqen_ai.training.model import RizqenLanguageModel
from rizqen_ai.training.tokenizer import ByteTokenizer
from rizqen_ai.training.train import get_batch, load_checkpoint, model_config, save_checkpoint


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    text = "RIZQEN — hello 🌍"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert max(tokenizer.encode(text)) < tokenizer.vocab_size


def test_model_logits_and_loss_shapes():
    model = RizqenLanguageModel(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    tokens = torch.randint(0, 256, (2, 12))
    targets = torch.randint(0, 256, (2, 12))
    logits, loss = model(tokens, targets)
    assert logits.shape == (2, 12, 256)
    assert loss is not None and torch.isfinite(loss)


def test_model_rejects_context_longer_than_block_size():
    model = RizqenLanguageModel(block_size=8, n_embd=32, n_head=4, n_layer=1)
    with pytest.raises(ValueError, match="exceeds block size"):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_training_batch_is_next_byte_shifted():
    data = torch.arange(100)
    x, y = get_batch(data, batch_size=4, block_size=8, device=torch.device("cpu"))
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_checkpoint_restores_model_and_optimizer(tmp_path):
    model = RizqenLanguageModel(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, 256, (2, 12))
    _, loss = model(tokens, tokens)
    loss.backward()
    optimizer.step()
    path = tmp_path / "resume.pt"
    config = model_config(model)
    training = {"total_steps": 7, "from_scratch": True}
    save_checkpoint(path, model, optimizer, config, training)

    restored = RizqenLanguageModel(**config)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    metadata = load_checkpoint(path, restored, restored_optimizer, torch.device("cpu"))
    assert metadata == training
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])


def test_checkpoint_rejects_incompatible_model(tmp_path):
    model = RizqenLanguageModel(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "resume.pt"
    save_checkpoint(path, model, optimizer, model_config(model), {})
    incompatible = RizqenLanguageModel(block_size=32, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    other_optimizer = torch.optim.AdamW(incompatible.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, incompatible, other_optimizer, torch.device("cpu"))
