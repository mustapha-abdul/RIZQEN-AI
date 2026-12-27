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

def test_attention_cannot_see_future_tokens():
    torch.manual_seed(123)
    model = RizqenLanguageModel(block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model.eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 99, 100]])
    with torch.no_grad():
        first_logits, _ = model(first)
        changed_logits, _ = model(changed_future)
    # Predictions at positions 0..2 must not depend on tokens at positions 3..4.
    assert torch.allclose(first_logits[:, :3], changed_logits[:, :3], atol=1e-6)


def test_generation_stays_within_vocabulary_and_context():
    torch.manual_seed(7)
    model = RizqenLanguageModel(block_size=8, n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    prompt = torch.tensor([[65, 66, 67]])
    generated = model.generate(prompt, max_new_tokens=12, temperature=0.8)
    assert generated.shape == (1, 15)
    assert torch.all((generated >= 0) & (generated < 256))




def test_experimental_inference_loads_and_samples_checkpoint(tmp_path):
    from rizqen_ai.training.inference import generate_from_checkpoint

    model = RizqenLanguageModel(block_size=16, n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpoint_path = tmp_path / "experimental.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        model_config(model),
        {"total_steps": 3, "from_scratch": True},
    )

    result = generate_from_checkpoint(
        str(checkpoint_path),
        "RIZQEN",
        max_new_tokens=4,
        temperature=0.8,
    )
    assert result["text"].startswith("RIZQEN")
    assert result["generated_tokens"] == 4
    assert result["stage"] == "experimental"
    assert result["training"]["total_steps"] == 3
    assert "not a reliable" in result["warning"]


def test_experimental_inference_reports_missing_checkpoint(tmp_path):
    from rizqen_ai.training.inference import get_checkpoint_status

    status = get_checkpoint_status(str(tmp_path / "missing.pt"))
    assert status["configured"] is True
    assert status["available"] is False
