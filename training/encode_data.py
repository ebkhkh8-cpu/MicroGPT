"""Encode corpus files to uint16 token streams for efficient training."""
import argparse
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

def encode(source, destination, tokenizer):
    ids = []
    with source.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.extend(tokenizer.encode(line.rstrip()).ids)
                ids.append(tokenizer.token_to_id("</s>"))
    if not ids:
        raise RuntimeError(f"No tokens produced from {source}")
    if max(ids) >= 65536:
        raise ValueError("This uint16 pipeline requires vocab_size <= 65536")
    np.asarray(ids, dtype=np.uint16).tofile(destination)
    print(f"{destination}: {len(ids):,} tokens")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()
    corpus, out = Path(args.corpus_dir), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    encode(corpus / "train.txt", out / "train.bin", tok)
    encode(corpus / "validation.txt", out / "validation.bin", tok)

if __name__ == "__main__":
    main()
