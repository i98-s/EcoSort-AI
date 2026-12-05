import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent / "training"))
from train import EVAL_TF, build_model


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def stats(ms):
    return {"mean_ms": round(float(np.mean(ms)), 2), "median_ms": round(float(np.median(ms)), 2),
            "p95_ms": round(float(np.percentile(ms, 95)), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    model = build_model(pretrained=False)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    df = pd.read_csv(args.split)
    paths = df[df.split == "val"].path.sample(args.warmup + args.runs, random_state=42, replace=True)

    total, forward = [], []
    with torch.no_grad():
        for i, rel in enumerate(paths):
            t0 = time.perf_counter()
            with Image.open(Path(args.data_root) / rel) as im:
                x = EVAL_TF(im.convert("RGB").resize((224, 224), Image.BICUBIC)).unsqueeze(0)
            t1 = time.perf_counter()
            model(x).softmax(1)
            t2 = time.perf_counter()
            if i >= args.warmup:
                total.append((t2 - t0) * 1000)
                forward.append((t2 - t1) * 1000)

    result = {
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__, "runs": args.runs, "warmup": args.warmup,
        "end_to_end": stats(total), "model_only": stats(forward),
        "target_mean_ms": 100, "target_met": bool(np.mean(total) < 100),
        "note": "end_to_end uses already-224px validation images; large phone photos take longer to decode",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark_cpu.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
