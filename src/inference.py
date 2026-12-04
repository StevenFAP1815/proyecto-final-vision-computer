"""Load the trained model and predict on a list of frames (shared by the test scripts)."""

import json

import numpy as np
import torch
from PIL import Image

from src.config import CLASS_CODES, MODELS_DIR
from src.data import eval_transform, list_frames
from src.model import build_model

UNKNOWN_LABEL = "no reconocido"


def load_model():
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / "model.pt", weights_only=True))
    return model.eval()


def load_threshold():
    with open(MODELS_DIR / "threshold.json", encoding="utf-8") as file:
        return json.load(file)["threshold"]


def predict_images(model, images, batch_size=32, transform=None):
    """Return a (n, classes) array of probabilities for PIL images."""
    transform = transform or eval_transform()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([transform(image) for image in images[start:start + batch_size]])
            probabilities.append(torch.softmax(model(batch), dim=1).numpy())
    return np.concatenate(probabilities)


def predict_split(model, split, codes):
    """Return (samples, probabilities) for the frames of a split."""
    samples = list_frames(split, codes)
    images = [Image.open(path).convert("RGB") for path, _ in samples]
    return samples, predict_images(model, images)


def decide(probabilities, threshold):
    """App decision per image: class code, or UNKNOWN_LABEL under the threshold."""
    best = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    return [CLASS_CODES[i] if c >= threshold else UNKNOWN_LABEL for i, c in zip(best, confidence)]
