# MicroGPT

Three decoder-only language models sharing one multilingual byte-level BPE tokenizer and one tested implementation.

## Model family

| Model | Parameters (architecture estimate) | Layers | Width | Heads |
|---|---:|---:|---:|---:|
| GPT NANO | 15.76M | 7 | 384 | 6 |
| MicroGPT | 45.44M | 13 | 512 | 8 |
| GPT Mini | 98.83M | 13 | 768 | 12 |

All models use an 8,192-token shared vocabulary, 512-token context, learned position embeddings, pre-LayerNorm causal attention, GELU MLPs, and tied input/output embeddings. The parameter counts are calculated from the implementation, not guessed labels.

## Training pipeline

Run from the repository root with Python 3.11+.

```bash
pip install -r requirements.txt
pip install torch
python training/prepare_data.py
python training/train_tokenizer.py --vocab-size 8192
python training/encode_data.py
```

The corpus script streams Russian, Czech, and English Wikipedia datasets. It writes separate train and validation files. The shared tokenizer is trained only on the training split.

Train each model separately on a CUDA GPU:

```bash
python -m training.train --model gpt_nano --max-steps 20000
python -m training.train --model microgpt --max-steps 30000
python -m training.train --model gpt_mini --max-steps 40000 --batch-size 2 --grad-accum 16
```

Resume an interrupted run by adding `--resume`. Checkpoints are written under `outputs/<model>/latest.pt`; do not commit datasets or checkpoints to Git.

## Important

- GitHub Actions runs CPU tests only. It does **not** pretend to train 100M parameters on a CPU runner.
- Actual pretraining requires a CUDA GPU. A successful CI run verifies architecture and forward pass, not language quality.
- Start with a short smoke run on a small prepared corpus, inspect train/validation loss, then increase the token budget.
- Keep the same tokenizer JSON with all checkpoints. Never silently rebuild it after training starts.
