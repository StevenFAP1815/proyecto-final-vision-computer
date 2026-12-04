"""Robustness of the final model to controlled changes of the test images.

Each condition modifies every test image of the five app classes in the same
way (fixed seed), then measures the closed-set accuracy and, with the app
threshold, the share of images accepted and correctly classified:

  - light: darker (x0.5) and brighter (x1.5);
  - angle: rotation of 30 and 60 degrees;
  - occlusion: a gray rectangle covering 25 % or 50 % of the image area.

These are simulated conditions. They complement, and do not replace, photos
taken with the phone in real conditions.

Usage (from the project root):
    python -m scripts.robustness
"""

import json
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from src.config import CLASS_CODES, PAD_COLOR_RGB, RESULTS_DIR, SEED
from src.data import list_frames
from src.inference import decide, load_model, load_threshold, predict_images

OUTPUT_DIR = RESULTS_DIR / "robustness"


def brightness(factor):
    return lambda image, rng: ImageEnhance.Brightness(image).enhance(factor)


def rotation(degrees):
    return lambda image, rng: image.rotate(degrees, expand=True, fillcolor=PAD_COLOR_RGB)


def occlusion(area_fraction):
    """Gray rectangle with the given share of the image area, at a random position."""
    def apply(image, rng):
        image = image.copy()
        width, height = image.size
        side_w, side_h = int(width * area_fraction ** 0.5), int(height * area_fraction ** 0.5)
        x, y = rng.randint(0, width - side_w), rng.randint(0, height - side_h)
        ImageDraw.Draw(image).rectangle([x, y, x + side_w, y + side_h], fill=(128, 128, 128))
        return image
    return apply


CONDITIONS = {
    "original": lambda image, rng: image,
    "luz_oscura_x0.5": brightness(0.5),
    "luz_brillante_x1.5": brightness(1.5),
    "rotacion_30": rotation(30),
    "rotacion_60": rotation(60),
    "oclusion_25": occlusion(0.25),
    "oclusion_50": occlusion(0.50),
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, threshold = load_model(), load_threshold()
    samples = list_frames("test", CLASS_CODES)
    originals = [Image.open(path).convert("RGB") for path, _ in samples]
    true_codes = np.array([code for _, code in samples])

    results = {}
    for name, transform in CONDITIONS.items():
        rng = random.Random(SEED)
        images = [transform(image, rng) for image in originals]
        probabilities = predict_images(model, images)
        predicted = np.array(CLASS_CODES)[probabilities.argmax(axis=1)]
        decisions = np.array(decide(probabilities, threshold))
        results[name] = {
            "accuracy_closed_set": round(float((predicted == true_codes).mean()), 4),
            "accepted_and_correct": round(float((decisions == true_codes).mean()), 4),
            "accepted_rate": round(float((decisions != "no reconocido").mean()), 4),
        }
        print(f"{name:22s} {results[name]}")
        # Save one example image per condition for the report.
        transform(originals[0], random.Random(SEED)).save(OUTPUT_DIR / f"example_{name}.jpg")

    with open(OUTPUT_DIR / "robustness.json", "w", encoding="utf-8") as file:
        json.dump({"threshold": threshold, "images": len(samples), "conditions": results}, file, indent=2)


if __name__ == "__main__":
    main()
