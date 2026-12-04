"""Train the recognition model with transfer learning.

The whole MobileNetV3-Large network is fine-tuned. The new output layer starts
from random weights and uses a larger learning rate than the pretrained
backbone, which only needs small adjustments.

Model selection: the epoch with the lowest validation loss on the five app
classes is kept (models/model.pt). The test split is not used here.

Usage (from the project root):
    python -m scripts.train
"""

import argparse
import csv
import json
import platform
import time

import matplotlib
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from src.config import CLASS_CODES, MODELS_DIR, RESULTS_DIR, SEED
from src.data import FramesDataset, eval_transform, train_transform
from src.model import build_model, set_seed

matplotlib.use("Agg")  # write image files without opening windows
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIR = RESULTS_DIR / "training"


def parse_args():
    parser = argparse.ArgumentParser(description="Train the recognition model.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


def run_epoch(model, loader, loss_fn, optimizer=None):
    """One pass over the loader. Trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def save_curves(history, path):
    epochs = [row["epoch"] for row in history]
    figure, (loss_axis, acc_axis) = plt.subplots(1, 2, figsize=(10, 4))
    loss_axis.plot(epochs, [r["train_loss"] for r in history], label="Entrenamiento")
    loss_axis.plot(epochs, [r["val_loss"] for r in history], label="Validación")
    loss_axis.set(title="Pérdida (entropía cruzada)", xlabel="Época", ylabel="Pérdida")
    acc_axis.plot(epochs, [r["train_acc"] for r in history], label="Entrenamiento")
    acc_axis.plot(epochs, [r["val_acc"] for r in history], label="Validación")
    acc_axis.set(title="Exactitud", xlabel="Época", ylabel="Exactitud", ylim=(0, 1.02))
    for axis in (loss_axis, acc_axis):
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    args = parse_args()
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_data = FramesDataset("train", train_transform())
    val_data = FramesDataset("val", eval_transform())
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    print(f"Entrenamiento: {len(train_data)} imágenes · Validación: {len(val_data)} imágenes")

    model = build_model(pretrained=True)
    head_params = list(model.classifier[-1].parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    history, best_val_loss, best_epoch = [], float("inf"), 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
        scheduler.step()

        row = {"epoch": epoch, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
               "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
               "seconds": round(time.perf_counter() - epoch_start, 1)}
        history.append(row)
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), MODELS_DIR / "model.pt")
            marker = "  <- mejor"
        print(f"Época {epoch:2d} | pérdida {train_loss:.3f} / {val_loss:.3f} | "
              f"exactitud {train_acc:.3f} / {val_acc:.3f} | {row['seconds']} s{marker}")

    with open(OUTPUT_DIR / "history.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    save_curves(history, OUTPUT_DIR / "curves.png")

    best = history[best_epoch - 1]
    summary = {
        "architecture": "MobileNetV3-Large (ImageNet IMAGENET1K_V2), output layer replaced",
        "classes": CLASS_CODES,
        "train_images": len(train_data),
        "val_images": len(val_data),
        "hyperparameters": vars(args) | {"optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
                                         "loss": "CrossEntropyLoss", "seed": SEED},
        "best_epoch": best_epoch,
        "best_val_loss": best["val_loss"],
        "best_val_acc": best["val_acc"],
        "training_minutes": round((time.perf_counter() - start) / 60, 1),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "device": "cpu",
                        "processor": platform.processor()},
    }
    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print(f"\nMejor época: {best_epoch} (pérdida de validación {best['val_loss']}, "
          f"exactitud {best['val_acc']}). Modelo en {MODELS_DIR / 'model.pt'}")


if __name__ == "__main__":
    main()
