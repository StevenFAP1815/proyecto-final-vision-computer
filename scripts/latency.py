"""Measure the response time of the exported model on this computer.

Times one image at a time, as in the app: preprocessing (pad, resize,
normalize) plus ONNX Runtime inference. The first runs are discarded as
warm-up (loading and memory allocation).

The browser and phone times are measured in the app itself, which shows the
analysis time of every photo.

Usage (from the project root):
    python -m scripts.latency
"""

import json
import platform
import time

import numpy as np
import onnxruntime
from PIL import Image

from src.config import CLASS_CODES, MODELS_DIR, RESULTS_DIR
from src.data import eval_transform, list_frames

OUTPUT_DIR = RESULTS_DIR / "latency"
WARMUP_RUNS = 10
MEASURED_RUNS = 100


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session = onnxruntime.InferenceSession(str(MODELS_DIR / "model.onnx"), providers=["CPUExecutionProvider"])
    transform = eval_transform()
    samples = list_frames("test", CLASS_CODES)
    images = [Image.open(samples[i % len(samples)][0]).convert("RGB")
              for i in range(WARMUP_RUNS + MEASURED_RUNS)]

    times_ms = []
    for index, image in enumerate(images):
        start = time.perf_counter()
        tensor = transform(image).unsqueeze(0).numpy()
        session.run(None, {"image": tensor})
        elapsed = (time.perf_counter() - start) * 1000
        if index >= WARMUP_RUNS:
            times_ms.append(elapsed)

    times_ms = np.array(times_ms)
    result = {
        "device": f"{platform.processor()} · {platform.system()} {platform.release()}",
        "runtime": f"ONNX Runtime {onnxruntime.__version__} (CPU)",
        "runs": MEASURED_RUNS,
        "median_ms": round(float(np.median(times_ms)), 1),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 1),
        "max_ms": round(float(times_ms.max()), 1),
    }
    with open(OUTPUT_DIR / "latency_python.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
