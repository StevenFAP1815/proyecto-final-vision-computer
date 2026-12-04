"""Check the extracted frames for data leakage and write the count table.

Checks:
  1. Every frame belongs to a video listed in labels.csv and sits in the
     folder of that video's split and code.
  2. Each video appears in a single split.
  3. Each capture condition (session) feeds a single split.
  4. No frame of an unknown object (in_app = False) is in the train split.
  5. No identical image (same file hash) appears in two splits.
  6. Every app class has at least MIN_IMAGES_PER_SPLIT frames in each split.

Writes dataset/counts.csv (frames per instrument and split) and exits with
code 1 if any check fails.

Usage:
    python scripts/check_dataset.py
"""

import argparse
import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LABELS = PROJECT_ROOT / "dataset" / "labels.csv"
DEFAULT_FRAMES = PROJECT_ROOT / "data" / "frames"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "counts.csv"

SPLITS = ["train", "val", "test"]
MIN_IMAGES_PER_SPLIT = 30
FRAME_NAME_PATTERN = re.compile(r"^(?P<video>.+)_f\d{4}\.jpg$")


def parse_args():
    parser = argparse.ArgumentParser(description="Check the dataset split and count the frames.")
    parser.add_argument("--labels", default=DEFAULT_LABELS, type=Path)
    parser.add_argument("--frames", default=DEFAULT_FRAMES, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    return parser.parse_args()


def load_labels(labels_path):
    """Return ({video: row}, [errors]). A repeated video name is an error."""
    labels, errors = {}, []
    with open(labels_path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["video"] in labels:
                errors.append(f"[2] Video repetido en labels.csv: {row['video']}")
            labels[row["video"]] = row
    return labels, errors


def file_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_frames(frames_root, labels):
    """Checks 1, 2 (on the folders), 4 and 5. Return (errors, counts)."""
    errors = []
    counts = defaultdict(int)          # (code, split) -> frames
    hashes = defaultdict(set)          # hash -> {split}
    splits_by_video = defaultdict(set)  # video -> {split} where its frames are

    for frame in sorted(frames_root.rglob("*.jpg")):
        split, code = frame.parent.parent.name, frame.parent.name
        match = FRAME_NAME_PATTERN.match(frame.name)
        row = labels.get(match.group("video")) if match else None

        if row is None:
            errors.append(f"[1] Fotograma sin video en labels.csv: {frame.name}")
            continue
        if (row["split"], row["code"]) != (split, code):
            errors.append(f"[1] {frame.name} está en {split}/{code} "
                          f"pero su video es {row['split']}/{row['code']}")
        if split == "train" and row["in_app"] == "False":
            errors.append(f"[4] Objeto desconocido en train: {frame.name}")

        counts[(code, split)] += 1
        hashes[file_hash(frame)].add(split)
        splits_by_video[row["video"]].add(split)

    for video, splits in splits_by_video.items():
        if len(splits) > 1:
            errors.append(f"[2] Fotogramas del video {video} en varias particiones: {sorted(splits)}")
    for splits in hashes.values():
        if len(splits) > 1:
            errors.append(f"[5] Imagen idéntica en varias particiones: {sorted(splits)}")
    return errors, counts


def check_conditions(labels):
    """Check 3: each capture condition feeds a single split."""
    errors = []
    splits_by_condition = defaultdict(set)
    for row in labels.values():
        splits_by_condition[row["condition"]].add(row["split"])
    for condition, splits in splits_by_condition.items():
        if len(splits) > 1:
            errors.append(f"[3] La condición {condition} aparece en {sorted(splits)}")
    return errors


def build_count_rows(labels, counts):
    products = {}
    for row in labels.values():
        products[row["code"]] = (row["product"], row["in_app"])

    rows = []
    for code in sorted(products):
        product, in_app = products[code]
        row = {"code": code, "product": product, "in_app": in_app}
        for split in SPLITS:
            row[split] = counts.get((code, split), 0)
        row["total"] = sum(row[split] for split in SPLITS)
        rows.append(row)
    return rows


def check_minimum(count_rows):
    """Check 6: every app class has enough frames in every split."""
    return [f"[6] {row['code']} tiene {row[split]} fotogramas en {split} (mínimo {MIN_IMAGES_PER_SPLIT})"
            for row in count_rows if row["in_app"] == "True"
            for split in SPLITS if row[split] < MIN_IMAGES_PER_SPLIT]


def write_counts(output_path, count_rows):
    totals = {"code": "total", "product": "", "in_app": ""}
    for column in SPLITS + ["total"]:
        totals[column] = sum(row[column] for row in count_rows)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["code", "product", "in_app"] + SPLITS + ["total"])
        writer.writeheader()
        writer.writerows(count_rows + [totals])
    return totals


def main():
    args = parse_args()
    if not args.frames.is_dir():
        sys.exit(f"Error: no existe la carpeta de fotogramas: {args.frames}")

    labels, label_errors = load_labels(args.labels)
    frame_errors, counts = check_frames(args.frames, labels)
    count_rows = build_count_rows(labels, counts)
    errors = label_errors + frame_errors + check_conditions(labels) + check_minimum(count_rows)
    totals = write_counts(args.output, count_rows)

    print(f"{'código':<7} {'en app':<7} {'train':>6} {'val':>6} {'test':>6} {'total':>6}")
    for row in count_rows + [totals]:
        print(f"{row['code']:<7} {row['in_app']:<7} "
              f"{row['train']:>6} {row['val']:>6} {row['test']:>6} {row['total']:>6}")
    print(f"\nTabla escrita en {args.output}")

    if errors:
        print(f"\n{len(errors)} problema(s) encontrado(s):")
        for error in errors:
            print(f"  {error}")
        sys.exit(1)
    print("\nSin fuga de datos: las 6 comprobaciones pasaron.")


if __name__ == "__main__":
    main()
