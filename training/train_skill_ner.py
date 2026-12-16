import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ml.skill_ner import LABELS, MODEL_DIR, decode_spans, encode_with_labels

DATA_DIR = ROOT / "datasets" / "skill_ner"


def load(name: str) -> list[dict]:
    with (DATA_DIR / f"{name}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def span_f1(model, tokenizer, records: list[dict], device: str, batch_size: int = 64) -> dict:
    tp = fp = fn = 0
    model.eval()
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        encoded = tokenizer([r["text"] for r in batch], return_offsets_mapping=True, truncation=True, max_length=128, padding=True, return_tensors="pt")
        offsets = encoded.pop("offset_mapping")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits
        predictions = logits.argmax(-1).cpu().numpy()
        for row, record in enumerate(batch):
            predicted = {tuple(s) for s, _ in decode_spans(predictions[row], offsets[row].tolist(), np.ones(len(predictions[row])))}
            gold = {tuple(s) for s in record["spans"]}
            tp += len(predicted & gold)
            fp += len(predicted - gold)
            fn += len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def main() -> None:
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="distilbert-base-cased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}
    ).to(device)

    train, val = load("train"), load("val")
    features = [encode_with_labels(tokenizer, r["text"], r["spans"]) for r in train]

    def collate(batch):
        width = max(len(f["input_ids"]) for f in batch)
        pad = tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor([f["input_ids"] + [pad] * (width - len(f["input_ids"])) for f in batch]),
            "attention_mask": torch.tensor([[1] * len(f["input_ids"]) + [0] * (width - len(f["input_ids"])) for f in batch]),
            "labels": torch.tensor([f["labels"] + [-100] * (width - len(f["labels"])) for f in batch]),
        }

    loader = DataLoader(features, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    history, best_f1 = [], -1.0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {np.mean(losses[-25:]):.4f}", flush=True)
        val_metrics = span_f1(model, tokenizer, val, device)
        history.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), "val": val_metrics})
        print(f"epoch {epoch} done: train loss {np.mean(losses):.4f} val {val_metrics}", flush=True)
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

    report = {
        "base_model": args.base_model,
        "device": device,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "train_size": len(train),
        "val_size": len(val),
        "training_seconds": round(time.time() - started, 1),
        "history": history,
        "selected_by": "best validation span F1",
    }
    (MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
