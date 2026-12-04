"""Project-wide constants: paths, classes and preprocessing parameters.

The web app repeats the preprocessing in JavaScript using the values that
scripts/export_onnx.py writes to models/model_config.json, so both sides stay
in sync.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_CSV = PROJECT_ROOT / "dataset" / "labels.csv"
FRAMES_DIR = PROJECT_ROOT / "data" / "frames"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42

# App classes, in the order of the model outputs.
CLASS_CODES = ["obj01", "obj02", "obj03", "obj04", "obj06"]

# Unknown object used to calibrate the confidence threshold (validation only).
CALIBRATION_UNKNOWN_CODE = "obj05"

IMAGE_SIZE = 224
# ImageNet statistics: the pretrained backbone expects inputs normalized this way.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Padding color = ImageNet mean, so padded areas become 0 after normalization.
PAD_COLOR_RGB = tuple(round(channel * 255) for channel in IMAGENET_MEAN)
