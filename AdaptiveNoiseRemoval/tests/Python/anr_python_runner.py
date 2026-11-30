
import json
import sys
from pathlib import Path
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Python"))
from anr_wrapper import AdaptiveNoiseRemoval


def read_pnm(path: Path):
    img = Image.open(path)
    arr = np.array(img)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return arr


def write_pnm(path: Path, arr: np.ndarray):
    arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    Image.fromarray(arr, 'L' if arr.ndim == 2 else 'RGB').save(path)


def main():
    if len(sys.argv) < 4:
        print("Usage: anr_python_runner.py <input.pnm> <output.pnm> <metrics.json> [runs] [warmup]", file=sys.stderr)
        raise SystemExit(2)
    input_path = Path(sys.argv[1]); output_path = Path(sys.argv[2]); json_path = Path(sys.argv[3])
    runs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    warmup = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    img = read_pnm(input_path)
    engine = AdaptiveNoiseRemoval()
    elapsed = []
    last = None
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        last = engine.process(img)
        t1 = time.perf_counter()
        if i >= warmup:
            elapsed.append((t1 - t0) * 1000.0)
    elapsed_sorted = sorted(elapsed)
    median = elapsed_sorted[len(elapsed_sorted)//2]
    write_pnm(output_path, last['denoised'])
    payload = {
        'engine': 'python',
        'median_elapsed_ms': median,
        'warmup': warmup,
        'runs': runs,
        'diagnostics': last['diagnostics'],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
