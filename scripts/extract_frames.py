"""Extract frames from the videos listed in dataset/labels.csv.

One frame per second (FRAMES_PER_SECOND) so that consecutive frames show the
instrument from a noticeably different angle. Each frame is resized so its
short side is SHORT_SIDE pixels, which keeps enough detail for a 224 px model
input while using little disk space.

Output layout:
    data/frames/{split}/{code}/{video}_fNNNN.jpg

Videos of instruments that are not app classes (in_app = False) are skipped in
the train split: the model must never see the unknown objects during training.

Usage:
    python scripts/extract_frames.py --videos-dir "C:/path/to/videos"
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LABELS = PROJECT_ROOT / "dataset" / "labels.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "frames"

FRAMES_PER_SECOND = 1
SHORT_SIDE = 512
JPEG_QUALITY = 2  # ffmpeg scale for JPEG: 2 (best) to 31 (worst)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from the dataset videos.")
    parser.add_argument("--videos-dir", required=True, type=Path,
                        help="Folder that contains the videos (searched recursively).")
    parser.add_argument("--labels", default=DEFAULT_LABELS, type=Path,
                        help="Path to labels.csv.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path,
                        help="Root folder for the extracted frames.")
    parser.add_argument("--ffmpeg", default="ffmpeg",
                        help="ffmpeg executable (name in PATH or full path).")
    return parser.parse_args()


def load_labels(labels_path):
    with open(labels_path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def should_extract(row):
    """Unknown objects are never extracted for the train split."""
    return not (row["split"] == "train" and row["in_app"] == "False")


def extract_video(ffmpeg, video_path, output_dir, video_name):
    """Run ffmpeg once for one video and return the number of frames written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob(f"{video_name}_f*.jpg"):
        old_frame.unlink()  # avoid leftovers if the settings changed

    # ffmpeg rotates the frames automatically using the video metadata, so iw/ih
    # below already refer to the rotated frame.
    scale = (f"scale='if(gt(iw,ih),-2,{SHORT_SIDE})':'if(gt(iw,ih),{SHORT_SIDE},-2)'")
    command = [
        ffmpeg, "-loglevel", "error", "-y", "-i", str(video_path),
        "-vf", f"fps={FRAMES_PER_SECOND},{scale}",
        "-q:v", str(JPEG_QUALITY),
        str(output_dir / f"{video_name}_f%04d.jpg"),
    ]
    subprocess.run(command, check=True)
    return len(list(output_dir.glob(f"{video_name}_f*.jpg")))


def main():
    args = parse_args()
    if not args.videos_dir.is_dir():
        sys.exit(f"Error: no existe la carpeta de videos: {args.videos_dir}")

    video_paths = {path.stem: path for path in args.videos_dir.rglob("*.mp4")}
    rows = load_labels(args.labels)

    total, skipped = 0, []
    for row in rows:
        if not should_extract(row):
            skipped.append(row["video"])
            continue
        video_path = video_paths.get(row["video"])
        if video_path is None:
            sys.exit(f"Error: no se encontró el video {row['video']}.mp4 en {args.videos_dir}")

        output_dir = args.output / row["split"] / row["code"]
        count = extract_video(args.ffmpeg, video_path, output_dir, row["video"])
        total += count
        print(f"{row['video']}: {count} fotogramas")

    print(f"\nTotal: {total} fotogramas en {args.output}")
    for name in skipped:
        print(f"Omitido (objeto desconocido en train): {name}")


if __name__ == "__main__":
    main()
