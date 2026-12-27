"""Resumable next-token pretraining with PyTorch on CPU or CUDA."""
import argparse, hashlib, json, math, random, shutil, time
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from models.configs import MODEL_CONFIGS
from models.model import MicroGPTModel

def get_batch(data, batch_size, seq_len, device):
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError("Dataset is shorter than one training sequence")
    starts = torch.randint(max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i+seq_len].astype(np.int64)) for i in starts.tolist()])
    y = torch.stack([torch.from_numpy(data[i+1:i+seq_len+1].astype(np.int64)) for i in starts.tolist()])
    return x.to(device), y.to(device)

@torch.no_grad()
def evaluate(model, val, batch_size, seq_len, device, batches=20):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(val, batch_size, seq_len, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_CONFIGS, required=True)
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch device: {device}", flush=True)
    cfg = MODEL_CONFIGS[args.model]
    out = Path(args.out_dir or f"outputs/{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    train = np.memmap(Path(args.data_dir)/"train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(Path(args.data_dir)/"validation.bin", dtype=np.uint16, mode="r")
    tokenizer_path = Path(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != cfg.vocab_size:
        raise SystemExit(f"Tokenizer has {tokenizer.get_vocab_size()} tokens; model expects {cfg.vocab_size}. Retrain tokenizer at 8192.")
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    shutil.copy2(tokenizer_path, out / "tokenizer.json")
    model = MicroGPTModel(cfg).to(device)
    print(f"{cfg.name}: {sum(x.numel() for x in model.parameters()):,} parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9,0.95), weight_decay=0.1)
    start_step, best_val = 0, float("inf")
    checkpoint = out / "latest.pt"
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]; best_val = state.get("best_val", best_val)
        print(f"Resumed at step {start_step}")

    model.train()
    started = time.time()
    for step in range(start_step, args.max_steps):
        progress = step / max(1, args.max_steps)
        if step < args.warmup_steps:
            lr = args.learning_rate * (step + 1) / max(1, args.warmup_steps)
        else:
            decay = 0.5 * (1 + math.cos(math.pi * min(1.0, (progress - args.warmup_steps/max(1,args.max_steps)) / max(1e-8, 1-args.warmup_steps/max(1,args.max_steps)))))
            lr = args.min_lr + decay * (args.learning_rate - args.min_lr)
        for group in optimizer.param_groups: group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train, args.batch_size, cfg.context_length, device)
            if device == "cuda" and torch.cuda.is_bf16_supported():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
            else:
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            loss.backward()
            loss_value += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        current = step + 1
        if current % args.eval_interval == 0 or current == 1:
            val_loss = evaluate(model, val, args.batch_size, cfg.context_length, device)
            best_val = min(best_val, val_loss)
            print(f"step {current}/{args.max_steps} train_loss={loss_value:.4f} val_loss={val_loss:.4f} lr={lr:.2e} elapsed={time.time()-started:.0f}s", flush=True)
        if current % args.save_interval == 0 or current == args.max_steps:
            state = {"step": current, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "config": cfg.__dict__, "best_val": best_val, "seed": args.seed, "tokenizer_sha256": tokenizer_sha256}
            temp = out / "latest.tmp"
            torch.save(state, temp); temp.replace(checkpoint)
            (out / "training_config.json").write_text(json.dumps({"model": args.model, "steps": current, "best_val": best_val, "config": cfg.__dict__, "tokenizer_sha256": tokenizer_sha256}, indent=2), encoding="utf-8")
    print(f"Finished {cfg.name}. Checkpoint: {checkpoint}")

if __name__ == "__main__":
    main()
