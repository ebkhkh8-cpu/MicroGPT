"""Canonical model sizes for the MicroGPT family."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelConfig:
    name: str
    vocab_size: int = 8192
    context_length: int = 512
    d_model: int = 384
    n_layers: int = 7
    n_heads: int = 6
    dropout: float = 0.0

    @property
    def d_ff(self) -> int:
        return 4 * self.d_model

    def parameter_count(self) -> int:
        # Token + learned position embeddings, tied token/output weights.
        total = self.vocab_size * self.d_model + self.context_length * self.d_model
        # QKV + output projection, MLP (4x), two LayerNorms per block.
        total += self.n_layers * (12 * self.d_model**2 + 13 * self.d_model)
        # Final LayerNorm.
        return total + 2 * self.d_model

MODEL_CONFIGS = {
    "gpt_nano": ModelConfig("GPT NANO", d_model=384, n_layers=7, n_heads=6),
    "microgpt": ModelConfig("MicroGPT", d_model=512, n_layers=13, n_heads=8),
    "gpt_mini": ModelConfig("GPT Mini", d_model=768, n_layers=13, n_heads=12),
}

if __name__ == "__main__":
    for key, cfg in MODEL_CONFIGS.items():
        print(f"{key}: {cfg.parameter_count():,} parameters ({cfg.parameter_count()/1e6:.3f}M)")
