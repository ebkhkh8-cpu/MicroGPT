import torch
from models.configs import MODEL_CONFIGS
from models.model import MicroGPTModel

def test_parameter_budgets():
    expected = {"gpt_nano": (15_000_000, 16_000_000),
                "microgpt": (45_000_000, 46_000_000),
                "gpt_mini": (98_000_000, 100_000_000)}
    for key, cfg in MODEL_CONFIGS.items():
        low, high = expected[key]
        assert low <= cfg.parameter_count() <= high

def test_small_forward_shape():
    cfg = MODEL_CONFIGS["gpt_nano"]
    model = MicroGPTModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(loss)
