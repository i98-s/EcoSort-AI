import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 42
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    NORMALIZE,
])
EVAL_TF = transforms.Compose([transforms.ToTensor(), NORMALIZE])


class WasteDataset(Dataset):
    def __init__(self, df, root, tf):
        self.df, self.root, self.tf = df.reset_index(drop=True), Path(root), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(self.root / row.path) as im:
            return self.tf(im.convert("RGB")), CLASSES.index(row.label)


def build_model(pretrained=True):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(y)
            preds += logits.argmax(1).tolist()
            targets += y.tolist()
    return total / len(targets), accuracy_score(targets, preds), f1_score(targets, preds, average="macro")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/processed")
    p.add_argument("--split", default="data/split.csv")
    p.add_argument("--out", default="weights")
    p.add_argument("--reports", default="reports")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.split)
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    train_dl = DataLoader(WasteDataset(train_df, args.data_root, TRAIN_TF), args.batch_size,
                          shuffle=True, num_workers=2, pin_memory=True)
    val_dl = DataLoader(WasteDataset(val_df, args.data_root, EVAL_TF), args.batch_size, num_workers=2)

    # class weights instead of oversampling: handles the small trash class without repeating its images
    counts = train_df.label.value_counts().reindex(CLASSES).to_numpy()
    weights = torch.tensor(len(train_df) / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), seed=SEED, weight_decay=1e-2, imbalance="class_weights")
    (reports / "config.json").write_text(json.dumps(config, indent=2))
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, criterion, device, optimizer, scaler)
        va = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr[0], train_acc=tr[1], train_f1=tr[2],
                            val_loss=va[0], val_acc=va[1], val_f1=va[2]))
        pd.DataFrame(history).to_csv(reports / "history.csv", index=False)
        print(f"{epoch:02d} train loss {tr[0]:.3f} f1 {tr[2]:.3f} | val loss {va[0]:.3f} acc {va[1]:.3f} f1 {va[2]:.3f}")
        if va[2] > best:
            best = va[2]
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES}, out / "best_mobilenetv2.pt")
    print(f"best val macro-F1: {best:.4f}")


if __name__ == "__main__":
    main()
