"""Choose the confidence threshold with validation data.

Confidence = highest softmax probability of the model. For every candidate
threshold t (0.00 to 1.00), on the validation split:

  - known_ok: share of app-class images that are accepted (confidence >= t)
    AND correctly classified;
  - unknown_rejected: share of unknown-object images (obj05) that are rejected
    (confidence < t).

The chosen threshold maximizes the mean of both rates, so it weighs equally
"show the right sheet" and "do not show a sheet for an unknown object". The
test split is not used here.

Usage (from the project root):
    python -m scripts.calibrate_threshold
"""

import csv
import json

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import CALIBRATION_UNKNOWN_CODE, CLASS_CODES, MODELS_DIR, RESULTS_DIR
from src.data import FramesDataset, eval_transform
from src.model import build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIR = RESULTS_DIR / "threshold"
THRESHOLD_FILE = MODELS_DIR / "threshold.json"


def predict(model, dataset):
    """Return (confidence, predicted index, true label) arrays."""
    confidences, predictions, labels = [], [], []
    with torch.no_grad():
        for images, batch_labels in DataLoader(dataset, batch_size=32):
            probabilities = torch.softmax(model(images), dim=1)
            confidence, predicted = probabilities.max(dim=1)
            confidences.append(confidence)
            predictions.append(predicted)
            labels.append(batch_labels)
    return (torch.cat(confidences).numpy(), torch.cat(predictions).numpy(),
            torch.cat(labels).numpy())


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / "model.pt", weights_only=True))
    model.eval()

    dataset = FramesDataset("val", eval_transform(), codes=CLASS_CODES + [CALIBRATION_UNKNOWN_CODE])
    confidence, predicted, label = predict(model, dataset)
    known = label >= 0
    correct = known & (predicted == label)

    thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    rows = []
    for t in thresholds:
        accepted = confidence >= t
        known_ok = (accepted & correct)[known].mean()
        unknown_rejected = (~accepted)[~known].mean()
        rows.append({"threshold": t, "known_ok": round(known_ok, 4),
                     "unknown_rejected": round(unknown_rejected, 4),
                     "score": round((known_ok + unknown_rejected) / 2, 4)})
    best = max(rows, key=lambda r: (r["score"], -r["threshold"]))

    with open(OUTPUT_DIR / "threshold_sweep.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure, (curve_axis, hist_axis) = plt.subplots(1, 2, figsize=(11, 4))
    curve_axis.plot(thresholds, [r["known_ok"] for r in rows], label="Conocidos aceptados y correctos")
    curve_axis.plot(thresholds, [r["unknown_rejected"] for r in rows], label=f"{CALIBRATION_UNKNOWN_CODE} rechazado")
    curve_axis.plot(thresholds, [r["score"] for r in rows], "--", label="Promedio")
    curve_axis.axvline(best["threshold"], color="gray", linestyle=":")
    curve_axis.set(title=f"Umbral elegido: {best['threshold']:.2f}", xlabel="Umbral de confianza",
                   ylabel="Proporción", ylim=(0, 1.02))
    bins = np.linspace(0, 1, 21)
    hist_axis.hist(confidence[known], bins=bins, alpha=0.6, label="Clases de la app")
    hist_axis.hist(confidence[~known], bins=bins, alpha=0.6, label=CALIBRATION_UNKNOWN_CODE)
    hist_axis.axvline(best["threshold"], color="gray", linestyle=":")
    hist_axis.set(title="Confianza en validación", xlabel="Confianza (softmax máximo)", ylabel="Imágenes")
    for axis in (curve_axis, hist_axis):
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "threshold.png", dpi=150)
    plt.close(figure)

    result = {
        "threshold": float(best["threshold"]),
        "criterion": "max mean(known accepted and correct, unknown rejected) on validation",
        "validation_known_images": int(known.sum()),
        "validation_unknown_images": int((~known).sum()),
        "unknown_code": CALIBRATION_UNKNOWN_CODE,
        "known_ok_at_threshold": best["known_ok"],
        "unknown_rejected_at_threshold": best["unknown_rejected"],
        "validation_accuracy_without_threshold": round(float(correct[known].mean()), 4),
    }
    with open(THRESHOLD_FILE, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
