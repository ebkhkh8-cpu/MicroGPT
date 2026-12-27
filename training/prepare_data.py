"""Stream public text datasets into deterministic train/validation UTF-8 files."""
import argparse
import random
from pathlib import Path
from datasets import load_dataset

SOURCES = [
    ("wikimedia/wikipedia", "20231101.ru", "ru"),
    ("wikimedia/wikipedia", "20231101.cs", "cs"),
    ("wikimedia/wikipedia", "20231101.en", "en"),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/corpus")
    parser.add_argument("--max-docs-per-language", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    train_path, val_path = out / "train.txt", out / "validation.txt"
    counts = {}
    with train_path.open("w", encoding="utf-8") as train, val_path.open("w", encoding="utf-8") as val:
        for dataset_name, config, language in SOURCES:
            print(f"Streaming {dataset_name}/{config} ...")
            ds = load_dataset(dataset_name, config, split="train", streaming=True)
            count = 0
            for row in ds:
                text = row.get("text") or row.get("content") or ""
                text = " ".join(str(text).split())
                if len(text) < 80:
                    continue
                # Stable split by a seeded per-document draw; do not use validation for tokenizer training.
                target = val if rng.random() < 0.02 else train
                target.write(f"<|{language}|> {text}\n")
                count += 1
                if count >= args.max_docs_per_language:
                    break
            counts[language] = count
            print(f"{language}: {count:,} documents")
    print(f"Saved {train_path} and {val_path}; counts={counts}")

if __name__ == "__main__":
    main()
