"""Export the trained model to ONNX and write the configuration for the web app.

ONNX is an open format that ONNX Runtime can execute in many environments,
including the web browser (ONNX Runtime Web). The export is checked by
comparing ONNX Runtime and PyTorch outputs on real validation images.

The exported model includes the softmax, so the app receives probabilities.

Usage (from the project root):
    python -m scripts.export_onnx
"""

import json

import numpy as np
import onnxruntime
import torch
from torch import nn

from src.config import (CLASS_CODES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, MODELS_DIR,
                        PAD_COLOR_RGB)
from src.data import FramesDataset, eval_transform
from src.model import build_model

ONNX_FILE = MODELS_DIR / "model.onnx"
CONFIG_FILE = MODELS_DIR / "model_config.json"


class ModelWithSoftmax(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return torch.softmax(self.model(images), dim=1)


def main():
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / "model.pt", weights_only=True))
    exported = ModelWithSoftmax(model).eval()

    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(exported, (dummy,), ONNX_FILE, input_names=["image"],
                      output_names=["probabilities"], opset_version=17,
                      dynamic_axes={"image": {0: "batch"}, "probabilities": {0: "batch"}},
                      dynamo=False)

    # Check: same probabilities in PyTorch and ONNX Runtime on 16 real images.
    dataset = FramesDataset("val", eval_transform())
    images = torch.stack([dataset[i][0] for i in range(0, len(dataset), len(dataset) // 16)][:16])
    with torch.no_grad():
        expected = exported(images).numpy()
    session = onnxruntime.InferenceSession(str(ONNX_FILE), providers=["CPUExecutionProvider"])
    obtained = session.run(None, {"image": images.numpy()})[0]
    max_difference = float(np.abs(expected - obtained).max())
    same_prediction = bool((expected.argmax(1) == obtained.argmax(1)).all())
    print(f"Diferencia máxima PyTorch vs ONNX: {max_difference:.2e} · misma predicción: {same_prediction}")
    if max_difference > 1e-4 or not same_prediction:
        raise SystemExit("Error: la exportación no reproduce el modelo de PyTorch.")

    with open(MODELS_DIR / "threshold.json", encoding="utf-8") as file:
        threshold = json.load(file)["threshold"]
    config = {
        "model_file": ONNX_FILE.name,
        "input_name": "image",
        "output_name": "probabilities",
        "classes": CLASS_CODES,
        "image_size": IMAGE_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "pad_color_rgb": PAD_COLOR_RGB,
        "threshold": threshold,
    }
    with open(CONFIG_FILE, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    size_mb = ONNX_FILE.stat().st_size / 1e6
    print(f"Modelo ONNX: {ONNX_FILE} ({size_mb:.1f} MB) · configuración: {CONFIG_FILE}")


if __name__ == "__main__":
    main()
