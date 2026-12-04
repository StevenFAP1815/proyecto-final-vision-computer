"""Evaluate the final model on the independent test split (session B).

Two views of the same predictions:
  - closed set: the class with the highest probability, no threshold
    (how well the model tells the five instruments apart);
  - with threshold: what the app shows (class code or "no reconocido").

Also measures the rejection rate of the unknown objects (obj05, obj07, obj08)
with the threshold fixed on validation. Nothing here changes the model or
the threshold.

Usage (from the project root):
    python -m scripts.evaluate
"""

import csv
import json

import matplotlib
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

from src.config import CLASS_CODES, RESULTS_DIR
from src.inference import UNKNOWN_LABEL, decide, load_model, load_threshold, predict_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIR = RESULTS_DIR / "test"
UNKNOWN_CODES = ["obj05", "obj07", "obj08"]


def orientation_of(path):
    return "vert" if "_vert_" in path.name else "plano"


def plot_matrix(matrix, row_labels, col_labels, title, path):
    figure, axis = plt.subplots(figsize=(1.2 * len(col_labels) + 2, 1.1 * len(row_labels) + 1.5))
    axis.imshow(matrix, cmap="Blues")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            axis.text(j, i, int(matrix[i, j]), ha="center", va="center", color=color)
    axis.set_xticks(range(len(col_labels)), col_labels, rotation=30, ha="right")
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.set(xlabel="Predicción", ylabel="Clase real", title=title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, threshold = load_model(), load_threshold()
    samples, probabilities = predict_split(model, "test", CLASS_CODES + UNKNOWN_CODES)
    codes = np.array([code for _, code in samples])
    orientations = np.array([orientation_of(path) for path, _ in samples])
    argmax_codes = np.array([CLASS_CODES[i] for i in probabilities.argmax(axis=1)])
    confidences = probabilities.max(axis=1)
    decisions = np.array(decide(probabilities, threshold))

    known = np.isin(codes, CLASS_CODES)
    y_true, y_closed, y_open = codes[known], argmax_codes[known], decisions[known]

    # Closed set (no threshold).
    closed = {
        "accuracy": round(accuracy_score(y_true, y_closed), 4),
        "f1_macro": round(f1_score(y_true, y_closed, average="macro"), 4),
        "per_class": classification_report(y_true, y_closed, labels=CLASS_CODES, output_dict=True,
                                           zero_division=0),
        "accuracy_by_orientation": {o: round(accuracy_score(y_true[orientations[known] == o],
                                                            y_closed[orientations[known] == o]), 4)
                                    for o in ["plano", "vert"]},
    }
    # With threshold (what the app shows). "no reconocido" counts as an error for known images.
    accepted = y_open != UNKNOWN_LABEL
    open_set = {
        "threshold": threshold,
        "accuracy": round(float((y_open == y_true).mean()), 4),
        "f1_macro": round(f1_score(y_true, y_open, labels=CLASS_CODES, average="macro", zero_division=0), 4),
        "accepted_rate": round(float(accepted.mean()), 4),
        "accuracy_among_accepted": round(float((y_open[accepted] == y_true[accepted]).mean()), 4)
        if accepted.any() else None,
    }
    # Unknown objects.
    rejection = {}
    for code in UNKNOWN_CODES:
        mask = codes == code
        accepted_as = decisions[mask][decisions[mask] != UNKNOWN_LABEL]
        rejection[code] = {
            "images": int(mask.sum()),
            "rejection_rate": round(float((decisions[mask] == UNKNOWN_LABEL).mean()), 4),
            "accepted_as": {c: int((accepted_as == c).sum()) for c in CLASS_CODES if (accepted_as == c).any()},
        }
    unknown_mask = np.isin(codes, UNKNOWN_CODES)
    rejection["all_unknown"] = {
        "images": int(unknown_mask.sum()),
        "rejection_rate": round(float((decisions[unknown_mask] == UNKNOWN_LABEL).mean()), 4),
    }

    metrics = {"test_known_images": int(known.sum()), "closed_set": closed,
               "with_threshold": open_set, "unknown_rejection": rejection}
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    with open(OUTPUT_DIR / "predictions.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "code", "orientation", "argmax", "confidence", "decision"]
                        + [f"p_{c}" for c in CLASS_CODES])
        for (path, code), orient, top, conf, decision, probs in zip(
                samples, orientations, argmax_codes, confidences, decisions, probabilities):
            writer.writerow([path.name, code, orient, top, round(float(conf), 4), decision]
                            + [round(float(p), 4) for p in probs])

    plot_matrix(confusion_matrix(y_true, y_closed, labels=CLASS_CODES), CLASS_CODES, CLASS_CODES,
                "Prueba · sin umbral", OUTPUT_DIR / "confusion_closed.png")
    all_rows = CLASS_CODES + UNKNOWN_CODES
    all_cols = CLASS_CODES + [UNKNOWN_LABEL]
    matrix = np.array([[int(((codes == r) & (decisions == c)).sum()) for c in all_cols] for r in all_rows])
    plot_matrix(matrix, all_rows, all_cols, f"Prueba · con umbral {threshold}", OUTPUT_DIR / "confusion_threshold.png")

    print(json.dumps({k: v for k, v in closed.items() if k != "per_class"}, indent=2))
    print(json.dumps(open_set, indent=2))
    print(json.dumps(rejection, indent=2))


if __name__ == "__main__":
    main()
