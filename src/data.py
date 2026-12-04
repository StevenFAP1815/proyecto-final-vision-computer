"""Dataset of extracted frames and the train / evaluation transforms."""

import csv

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import (CLASS_CODES, FRAMES_DIR, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                        LABELS_CSV, PAD_COLOR_RGB)


class PadToSquare:
    """Pad the shorter side so the whole frame fits in a square.

    Frames are vertical (512x910) or horizontal (910x512). Padding keeps the
    complete image, whereas a center crop could cut off an instrument that is
    not centered.
    """

    def __call__(self, image):
        width, height = image.size
        side = max(width, height)
        square = Image.new("RGB", (side, side), PAD_COLOR_RGB)
        square.paste(image, ((side - width) // 2, (side - height) // 2))
        return square


def train_transform():
    """Preprocessing plus data augmentation (see dataset/README.md)."""
    return transforms.Compose([
        PadToSquare(),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15, fill=PAD_COLOR_RGB),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform():
    """Deterministic preprocessing, identical to the one in the web app."""
    return transforms.Compose([
        PadToSquare(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def list_frames(split, codes):
    """Return [(path, code)] for the frames of a split whose code is in `codes`."""
    with open(LABELS_CSV, encoding="utf-8-sig", newline="") as file:
        videos = [row for row in csv.DictReader(file)
                  if row["split"] == split and row["code"] in codes]
    samples = []
    for video in videos:
        folder = FRAMES_DIR / split / video["code"]
        samples += [(path, video["code"]) for path in sorted(folder.glob(f"{video['video']}_f*.jpg"))]
    return samples


class FramesDataset(Dataset):
    """Frames of one split. Unknown objects get the label -1."""

    def __init__(self, split, transform, codes=CLASS_CODES):
        self.samples = list_frames(split, codes)
        self.transform = transform
        if not self.samples:
            raise FileNotFoundError(f"No hay fotogramas para '{split}'. Ejecute scripts/extract_frames.py.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, code = self.samples[index]
        image = Image.open(path).convert("RGB")
        label = CLASS_CODES.index(code) if code in CLASS_CODES else -1
        return self.transform(image), label
