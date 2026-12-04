import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 42
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
SPLIT_CSV = Path("data/split.csv")


def download_sources():
    import kagglehub
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download("garythung/trashnet", "dataset-resized.zip", repo_type="dataset")
    trashnet = RAW_DIR / "trashnet"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(trashnet)
    gd = Path(kagglehub.dataset_download("sumn2u/garbage-classification-v2"))
    return {"trashnet": trashnet, "garbage_v2": gd}


def collect(sources):
    items = []
    for source, root in sources.items():
        found = set()
        for path in sorted(root.rglob("*")):
            label = path.parent.name.lower().strip()
            if (label not in CLASSES or path.name.startswith(".") or "__MACOSX" in path.parts
                    or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
                continue
            try:
                with Image.open(path) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
            except Exception:
                print(f"corrupted: {path}")
                continue
            found.add(label)
            items.append({
                "file": path, "label": label, "source": source,
                "md5": hashlib.md5(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest(),
                "phash": imagehash.phash(rgb).hash.flatten(),
            })
        if found != set(CLASSES):
            sys.exit(f"{source}: missing class folders {set(CLASSES) - found}")
    return items


def deduplicate(items, threshold):
    hashes = np.array([it["phash"] for it in items])
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items) - 1):
        near = np.count_nonzero(hashes[i + 1:] != hashes[i], axis=1) <= threshold
        for j in np.flatnonzero(near) + i + 1:
            parent[find(int(j))] = find(i)

    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(find(i), []).append(it)
    # a group with conflicting labels is dropped entirely
    kept = [g[0] for g in groups.values() if len({it["label"] for it in g}) == 1]
    conflicts = sum(len(g) for g in groups.values() if len({it["label"] for it in g}) > 1)
    print(f"input {len(items)} | kept {len(kept)} | label-conflict images dropped {conflicts}")
    return kept


def save_and_split(items):
    rows = []
    for it in items:
        rel = Path(it["label"]) / f"{it['source']}_{it['md5']}.jpg"
        (OUT_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
        with Image.open(it["file"]) as im:
            ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.BICUBIC).save(
                OUT_DIR / rel, quality=95)
        rows.append({"path": rel.as_posix(), "label": it["label"], "source": it["source"]})

    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    train, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    for name, part in (("train", train), ("val", val), ("test", test)):
        df.loc[part.index, "split"] = name
    df.to_csv(SPLIT_CSV, index=False)
    print(pd.crosstab(df.label, df.split, margins=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=5)
    args = parser.parse_args()
    if SPLIT_CSV.exists():
        sys.exit(f"{SPLIT_CSV} already exists; refusing to overwrite the fixed split.")
    save_and_split(deduplicate(collect(download_sources()), args.threshold))


if __name__ == "__main__":
    main()
