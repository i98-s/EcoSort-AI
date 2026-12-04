import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1] / "training"))
from train import CLASSES, EVAL_TF, WasteDataset, build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--subset", choices=["val", "test"], default="val")
    p.add_argument("--final", action="store_true", help="required for the one-time test run")
    p.add_argument("--out", default="reports")
    args = p.parse_args()

    out = Path(args.out)
    report_path = out / f"{args.subset}_report.txt"
    if args.subset == "test" and (not args.final or report_path.exists()):
        sys.exit("test is used once: pass --final, and no earlier test report may exist.")
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    df = pd.read_csv(args.split)
    df = df[df.split == args.subset].reset_index(drop=True)
    loader = DataLoader(WasteDataset(df, args.data_root, EVAL_TF), 64, num_workers=2)
    with torch.no_grad():
        probs = torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in loader]).numpy()
    y = np.array([CLASSES.index(c) for c in df.label])
    pred, conf = probs.argmax(1), probs.max(1)
    labels = list(range(len(CLASSES)))

    text = classification_report(y, pred, labels=labels, target_names=CLASSES, digits=4)
    rows = []
    for t in (0.0, 0.5, 0.65, 0.8, 0.9, 0.95):
        keep = conf >= t
        rows.append({"threshold": t, "coverage": keep.mean(),
                     "accuracy_on_answered": (pred[keep] == y[keep]).mean() if keep.any() else np.nan,
                     "errors_shown": int((pred[keep] != y[keep]).sum())})
    text += "\n" + pd.DataFrame(rows).to_string(index=False, float_format="%.4f") + "\n"
    report_path.write_text(text)
    print(text)

    ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=labels), display_labels=CLASSES).plot(
        cmap="Blues", xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(out / f"{args.subset}_confusion_matrix.png", dpi=150)

    wrong = df.assign(pred=[CLASSES[i] for i in pred], confidence=conf)[pred != y]
    wrong.sort_values("confidence", ascending=False).to_csv(out / f"{args.subset}_errors.csv", index=False)


if __name__ == "__main__":
    main()
