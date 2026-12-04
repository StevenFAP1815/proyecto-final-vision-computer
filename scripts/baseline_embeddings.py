"""Baseline without training: pretrained embeddings + cosine similarity.

The ImageNet MobileNetV3-Large (no fine-tuning) turns each image into a
960-value vector (embedding). Each class is represented by the mean embedding
of its training frames (centroid). A new image gets the class of the most
similar centroid (cosine similarity), and that similarity is its confidence.

The threshold is calibrated on validation with the same criterion as the
final model, and the results are measured on the same test split, so both
approaches can be compared directly.

Usage (from the project root):
    python -m scripts.baseline_embeddings
"""

import json

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from src.config import CALIBRATION_UNKNOWN_CODE, CLASS_CODES, RESULTS_DIR, SEED
from src.data import eval_transform, list_frames
from src.inference import UNKNOWN_LABEL
from src.model import set_seed
from torchvision import models

OUTPUT_DIR = RESULTS_DIR / "baseline"
TEST_UNKNOWN_CODES = ["obj05", "obj07", "obj08"]


def build_encoder():
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    model.classifier = torch.nn.Identity()  # keep the 960-value pooled features
    return model.eval()


def embed(encoder, split, codes):
    samples = list_frames(split, codes)
    transform = eval_transform()
    vectors = []
    with torch.no_grad():
        for start in range(0, len(samples), 32):
            batch = torch.stack([transform(Image.open(p).convert("RGB")) for p, _ in samples[start:start + 32]])
            vectors.append(torch.nn.functional.normalize(encoder(batch), dim=1).numpy())
    return np.array([code for _, code in samples]), np.concatenate(vectors)


def classify(vectors, centroids):
    similarity = vectors @ centroids.T
    return np.array(CLASS_CODES)[similarity.argmax(axis=1)], similarity.max(axis=1)


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    encoder = build_encoder()

    train_codes, train_vectors = embed(encoder, "train", CLASS_CODES)
    centroids = np.stack([train_vectors[train_codes == c].mean(axis=0) for c in CLASS_CODES])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    # Threshold on validation (same criterion as scripts/calibrate_threshold.py).
    val_codes, val_vectors = embed(encoder, "val", CLASS_CODES + [CALIBRATION_UNKNOWN_CODE])
    val_pred, val_sim = classify(val_vectors, centroids)
    known = np.isin(val_codes, CLASS_CODES)
    correct = known & (val_pred == val_codes)
    best_threshold, best_score = 0.0, -1.0
    for t in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        accepted = val_sim >= t
        score = ((accepted & correct)[known].mean() + (~accepted)[~known].mean()) / 2
        if score > best_score:
            best_threshold, best_score = float(t), float(score)

    # Test.
    test_codes, test_vectors = embed(encoder, "test", CLASS_CODES + TEST_UNKNOWN_CODES)
    test_pred, test_sim = classify(test_vectors, centroids)
    decisions = np.where(test_sim >= best_threshold, test_pred, UNKNOWN_LABEL)
    known = np.isin(test_codes, CLASS_CODES)
    y_true = test_codes[known]
    results = {
        "method": "MobileNetV3-Large ImageNet (sin ajuste) + similitud coseno a centroides de entrenamiento",
        "threshold": best_threshold,
        "validation_score_at_threshold": round(best_score, 4),
        "validation_accuracy_without_threshold": round(float(correct[np.isin(val_codes, CLASS_CODES)].mean()), 4),
        "test_closed_set": {
            "accuracy": round(accuracy_score(y_true, test_pred[known]), 4),
            "f1_macro": round(f1_score(y_true, test_pred[known], average="macro"), 4),
        },
        "test_with_threshold": {
            "accuracy": round(float((decisions[known] == y_true).mean()), 4),
            "accepted_rate": round(float((decisions[known] != UNKNOWN_LABEL).mean()), 4),
        },
        "test_unknown_rejection": {
            code: round(float((decisions[test_codes == code] == UNKNOWN_LABEL).mean()), 4)
            for code in TEST_UNKNOWN_CODES
        },
    }
    results["test_unknown_rejection"]["all_unknown"] = round(
        float((decisions[np.isin(test_codes, TEST_UNKNOWN_CODES)] == UNKNOWN_LABEL).mean()), 4)
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
