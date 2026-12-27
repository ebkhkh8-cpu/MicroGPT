"""Train one shared byte-level BPE tokenizer for all three models."""
import argparse
from pathlib import Path
from tokenizers import ByteLevelBPETokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus/train.txt")
    parser.add_argument("--output", default="tokenizer")
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    corpus = Path(args.corpus)
    if not corpus.exists():
        raise SystemExit(f"Corpus not found: {corpus}. Run prepare_data.py first.")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[str(corpus)], vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<|ru|>", "<|cs|>", "<|en|>"]
    )
    tokenizer.save_model(str(out))
    tokenizer._tokenizer.save(str(out / "tokenizer.json"))
    print(f"Tokenizer saved to {out}; vocab={tokenizer.get_vocab_size()}")

if __name__ == "__main__":
    main()
