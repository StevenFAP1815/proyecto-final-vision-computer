"""Error analysis on the test split: examples, breakdowns and Grad-CAM.

Reads results/test/predictions.csv (written by scripts/evaluate.py) and writes:
  - accuracy_by_class_orientation.csv: closed-set accuracy per class and shot type;
  - top_confusions.csv: most frequent (true class -> predicted class) errors;
  - errors_examples.png: misclassified test frames;
  - gradcam_*.png: Grad-CAM maps for correct, wrong and unknown-accepted frames.

Grad-CAM weights the feature maps of the last convolutional block by the
gradient of the predicted class score, which highlights the image regions
that pushed the model towards its decision. It shows whether the model looks
at the instrument or at the background, support or color tapes.

Usage (from the project root):
    python -m scripts.error_analysis
"""

import csv
from collections import Counter

import matplotlib
import numpy as np
import torch
from PIL import Image

from src.config import CLASS_CODES, FRAMES_DIR, IMAGENET_MEAN, IMAGENET_STD, RESULTS_DIR
from src.data import eval_transform
from src.inference import load_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEST_DIR = RESULTS_DIR / "test"
OUTPUT_DIR = RESULTS_DIR / "errors"
EXAMPLES_PER_GRID = 8


def load_predictions():
    with open(TEST_DIR / "predictions.csv", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def frame_path(row):
    return FRAMES_DIR / "test" / row["code"] / row["frame"]


def grad_cam(model, tensor):
    """Return (heatmap 224x224 in [0, 1], predicted index) for one input tensor."""
    activations, gradients = {}, {}
    layer = model.features[-1]
    forward_handle = layer.register_forward_hook(lambda m, i, o: activations.update(value=o))
    backward_handle = layer.register_full_backward_hook(lambda m, gi, go: gradients.update(value=go[0]))
    logits = model(tensor.unsqueeze(0))
    predicted = int(logits.argmax())
    model.zero_grad()
    logits[0, predicted].backward()
    forward_handle.remove()
    backward_handle.remove()

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations["value"]).sum(dim=1)).squeeze(0)
    cam = torch.nn.functional.interpolate(cam[None, None], size=tensor.shape[1:], mode="bilinear")[0, 0]
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.detach().numpy(), predicted


def to_display(tensor):
    """Undo the normalization to show the model input (padded, 224x224)."""
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def save_gradcam_grid(model, rows, title, path):
    if not rows:
        return
    transform = eval_transform()
    figure, axes = plt.subplots(2, len(rows), figsize=(2.6 * len(rows), 5.6))
    axes = np.array(axes).reshape(2, len(rows))
    for column, row in enumerate(rows):
        tensor = transform(Image.open(frame_path(row)).convert("RGB"))
        cam, predicted = grad_cam(model, tensor)
        image = to_display(tensor)
        axes[0, column].imshow(image)
        axes[1, column].imshow(image)
        axes[1, column].imshow(cam, cmap="jet", alpha=0.45)
        axes[0, column].set_title(f"real {row['code']}\npred {CLASS_CODES[predicted]} "
                                  f"({float(row['confidence']) * 100:.0f} %)", fontsize=8)
        for axis in axes[:, column]:
            axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def spread(rows, count):
    """Pick `count` rows spread over the list (deterministic, covers several videos)."""
    if len(rows) <= count:
        return rows
    return [rows[int(i * len(rows) / count)] for i in range(count)]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_predictions()
    known = [r for r in rows if r["code"] in CLASS_CODES]

    with open(OUTPUT_DIR / "accuracy_by_class_orientation.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["code", "orientation", "images", "accuracy_closed_set"])
        for code in CLASS_CODES:
            for orientation in ["plano", "vert"]:
                group = [r for r in known if r["code"] == code and r["orientation"] == orientation]
                accuracy = sum(r["argmax"] == code for r in group) / len(group)
                writer.writerow([code, orientation, len(group), round(accuracy, 4)])

    errors = [r for r in known if r["argmax"] != r["code"]]
    confusions = Counter((r["code"], r["argmax"]) for r in errors)
    with open(OUTPUT_DIR / "top_confusions.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true", "predicted", "images"])
        for (true, predicted), count in confusions.most_common():
            writer.writerow([true, predicted, count])

    figure, axes = plt.subplots(2, 4, figsize=(12, 7))
    for axis, row in zip(axes.flat, spread(errors, EXAMPLES_PER_GRID)):
        axis.imshow(Image.open(frame_path(row)))
        axis.set_title(f"real {row['code']} → {row['argmax']} ({float(row['confidence']) * 100:.0f} %)\n"
                       f"{row['orientation']}", fontsize=9)
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle("Errores en prueba (sin umbral)")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "errors_examples.png", dpi=130)
    plt.close(figure)

    model = load_model()
    correct = sorted([r for r in known if r["argmax"] == r["code"]], key=lambda r: r["code"])
    unknown_accepted = [r for r in rows if r["code"] not in CLASS_CODES and r["decision"] != "no reconocido"]
    save_gradcam_grid(model, spread(correct, 6), "Grad-CAM · aciertos", OUTPUT_DIR / "gradcam_correct.png")
    save_gradcam_grid(model, spread(errors, 6), "Grad-CAM · errores", OUTPUT_DIR / "gradcam_errors.png")
    save_gradcam_grid(model, spread(unknown_accepted, 6), "Grad-CAM · desconocidos aceptados",
                      OUTPUT_DIR / "gradcam_unknown_accepted.png")

    print("Errores por par (real -> predicho):")
    for (true, predicted), count in confusions.most_common():
        print(f"  {true} -> {predicted}: {count}")


if __name__ == "__main__":
    main()
