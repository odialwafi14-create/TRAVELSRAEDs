from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import CRNN
from app.image_utils import preprocess, INPUT_HEIGHT as HEIGHT, INPUT_WIDTH as WIDTH
from dataset_generator.synthetic import render_sample


class GeneratedDataset(Dataset):
    def __init__(self, count: int, seed: int):
        self.count, self.seed = count, seed
    def __len__(self): return self.count
    def __getitem__(self, index):
        image, label = render_sample(seed=self.seed + index * 7919)
        return preprocess(image).squeeze(0), torch.tensor([int(c) + 1 for c in label], dtype=torch.long), label


def collate(batch):
    images = torch.stack([x[0] for x in batch])
    targets = torch.cat([x[1] for x in batch])
    target_lengths = torch.tensor([len(x[1]) for x in batch], dtype=torch.long)
    labels = [x[2] for x in batch]
    return images, targets, target_lengths, labels


def greedy_decode(logits):
    probs = logits.softmax(-1)
    indices = probs.argmax(-1)
    results = []
    for row in indices:
        out, prev = [], -1
        for idx in row.tolist():
            if idx != 0 and idx != prev:
                out.append(str(idx - 1))
            prev = idx
        results.append("".join(out))
    return results


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def evaluate(model, loader, device):
    model.eval(); total = exact = chars = char_correct = edit_errors = 0
    with torch.inference_mode():
        for images, _, _, labels in loader:
            predictions = greedy_decode(model(images.to(device)))
            for pred, truth in zip(predictions, labels):
                total += 1; exact += int(pred == truth)
                chars += len(truth); char_correct += sum(a == b for a, b in zip(pred, truth))
                edit_errors += edit_distance(pred, truth)
    return {"samples": total, "exact_sequence_accuracy": exact / max(total, 1),
            "character_accuracy": char_correct / max(chars, 1),
            "character_error_rate": edit_errors / max(chars, 1)}


def main():
    p = argparse.ArgumentParser(description="Train CRNN+CTC on authorized synthetic digit images")
    p.add_argument("--samples", type=int, default=30000)
    p.add_argument("--validation-samples", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--output", type=Path, default=ROOT / "models" / "best_model.pt")
    args = p.parse_args()
    if min(args.samples, args.validation_samples, args.epochs, args.batch_size) <= 0:
        p.error("sample counts, epochs and batch size must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = GeneratedDataset(args.samples, args.seed)
    val_ds = GeneratedDataset(args.validation_samples, args.seed + 10_000_019)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, collate_fn=collate, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate)
    model = CRNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    best = -1.0; history = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for images, targets, target_lengths, _ in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            log_probs = logits.log_softmax(-1).transpose(0, 1)
            input_lengths = torch.full((images.size(0),), logits.size(1), dtype=torch.long)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, val_loader, device)
        scheduler.step(metrics["exact_sequence_accuracy"])
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if metrics["exact_sequence_accuracy"] > best:
            best = metrics["exact_sequence_accuracy"]
            torch.save({"state_dict": model.cpu().state_dict(), "architecture": "CRNN-CTC-v1",
                        "image_height": HEIGHT, "image_width": WIDTH,
                        "charset": "0123456789", "seed": args.seed,
                        "validation_metrics": metrics, "epoch": epoch}, args.output)
            model.to(device)
    report = {"device": str(device), "history": history, "best_validation_exact_accuracy": best,
              "note": "Synthetic validation only; test on a separate authorized real-world set before production."}
    report_path = args.output.with_suffix(".training_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved checkpoint: {args.output}\nSaved report: {report_path}")

if __name__ == "__main__": main()
