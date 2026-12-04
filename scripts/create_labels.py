"""Build dataset/labels.csv: one row per video with its labels and technical metadata.

The labels come from the file name (see dataset/README.md for the naming
convention), the product name comes from products/products.json and the
technical data (resolution, rotation, duration, frame rate, recording time)
comes from ffprobe.

The two manual-review columns (support_visible, background_objects) are left
empty the first time. If labels.csv already exists, their values are kept, so
the script can be run again without losing the manual review.

Usage:
    python scripts/create_labels.py --videos-dir "C:/path/to/videos"
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRODUCTS = PROJECT_ROOT / "products" / "products.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "labels.csv"

# objNN_{train|val|test}_{condition}_{plano|vert}_vN.mp4
VIDEO_NAME_PATTERN = re.compile(
    r"^(?P<code>obj\d{2})"
    r"_(?P<split>train|val|test)"
    r"_(?P<condition>cal-negro|nat-blanco|comb-azul)"
    r"_(?P<orientation>plano|vert)"
    r"_v(?P<take>\d+)\.mp4$"
)

SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
MANUAL_COLUMNS = ["support_visible", "background_objects"]
COLUMNS = [
    "video", "code", "product", "in_app", "split", "condition", "orientation", "take",
    "width", "height", "rotation", "frame_width", "frame_height",
    "duration_s", "fps", "creation_time_utc",
] + MANUAL_COLUMNS


def parse_args():
    parser = argparse.ArgumentParser(description="Create dataset/labels.csv from the video files.")
    parser.add_argument("--videos-dir", required=True, type=Path,
                        help="Folder that contains the videos (searched recursively).")
    parser.add_argument("--products", default=DEFAULT_PRODUCTS, type=Path,
                        help="Path to products.json.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path,
                        help="Path of the CSV file to write.")
    parser.add_argument("--ffprobe", default="ffprobe",
                        help="ffprobe executable (name in PATH or full path).")
    return parser.parse_args()


def load_products(products_path):
    """Return {code: product} from products.json."""
    with open(products_path, encoding="utf-8") as file:
        data = json.load(file)
    return {product["code"]: product for product in data["products"]}


def load_manual_review(output_path):
    """Return {video: {column: value}} for the manual columns of an existing CSV."""
    if not output_path.exists():
        return {}
    with open(output_path, encoding="utf-8-sig", newline="") as file:
        return {row["video"]: {col: row.get(col, "") for col in MANUAL_COLUMNS}
                for row in csv.DictReader(file)}


def probe_video(ffprobe, video_path):
    """Read the technical metadata of the first video stream with ffprobe."""
    command = [ffprobe, "-v", "error", "-select_streams", "v:0",
               "-show_streams", "-show_format", "-print_format", "json", str(video_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    stream = info["streams"][0]

    rotation = 0
    for side_data in stream.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = int(side_data["rotation"])

    # ffmpeg applies the rotation when extracting frames: at ±90° width and height swap.
    width, height = int(stream["width"]), int(stream["height"])
    frame_width, frame_height = (height, width) if abs(rotation) % 180 == 90 else (width, height)

    numerator, denominator = stream["r_frame_rate"].split("/")
    return {
        "width": width,
        "height": height,
        "rotation": rotation,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "duration_s": round(float(info["format"]["duration"]), 2),
        "fps": round(int(numerator) / int(denominator), 2),
        "creation_time_utc": info["format"].get("tags", {}).get("creation_time", ""),
    }


def build_rows(videos_dir, products, manual_review, ffprobe):
    rows, rejected = [], []
    for video_path in sorted(videos_dir.rglob("*.mp4")):
        match = VIDEO_NAME_PATTERN.match(video_path.name)
        if match is None:
            rejected.append(video_path.name)
            continue

        labels = match.groupdict()
        product = products.get(labels["code"])
        row = {
            "video": video_path.stem,
            "code": labels["code"],
            "product": product["name"] if product else "",
            "in_app": bool(product and product["in_app"]),
            "split": labels["split"],
            "condition": labels["condition"],
            "orientation": labels["orientation"],
            "take": int(labels["take"]),
        }
        row.update(probe_video(ffprobe, video_path))
        row.update(manual_review.get(row["video"], {col: "" for col in MANUAL_COLUMNS}))
        rows.append(row)

    rows.sort(key=lambda r: (SPLIT_ORDER[r["split"]], r["code"], r["orientation"], r["take"]))
    return rows, rejected


def main():
    args = parse_args()
    if not args.videos_dir.is_dir():
        sys.exit(f"Error: no existe la carpeta de videos: {args.videos_dir}")

    products = load_products(args.products)
    manual_review = load_manual_review(args.output)
    rows, rejected = build_rows(args.videos_dir, products, manual_review, args.ffprobe)

    for name in rejected:
        print(f"Nombre no reconocido (se omite): {name}")
    if not rows:
        sys.exit("Error: no se encontró ningún video con un nombre válido.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig adds a BOM so that Excel shows the accents correctly.
    with open(args.output, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} videos escritos en {args.output}")
    for split in SPLIT_ORDER:
        count = sum(1 for r in rows if r["split"] == split)
        print(f"  {split}: {count} videos")
    without_product = sorted({r["code"] for r in rows if not r["product"]})
    if without_product:
        print(f"  Códigos sin ficha en products.json: {', '.join(without_product)}")


if __name__ == "__main__":
    main()
