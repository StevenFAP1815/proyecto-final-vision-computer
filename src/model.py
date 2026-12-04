"""Recognition model: MobileNetV3-Large pretrained on ImageNet with a new output layer."""

import random

import numpy as np
import torch
from torch import nn
from torchvision import models

from src.config import CLASS_CODES


def build_model(pretrained=True):
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    # Replace the 1000-class ImageNet layer by one with an output per app class.
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(CLASS_CODES))
    return model


def set_seed(seed):
    """Fix every random generator so that training can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
