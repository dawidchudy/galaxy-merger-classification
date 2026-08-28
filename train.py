"""Train one CNN on one representation (raw, mod or res)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data import CATALOG, DATA_ROOT, attach_paths, group_split, load_catalog, load_cutout
from model import MergerCNN


class Cutouts(Dataset):
    """One normalised 128x128 cutout and its merger label per row of the catalogue."""

    def __init__(self, df, size=128):
        self.paths = df["path"].tolist()
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = load_cutout(self.paths[i], self.size)
        return image[None], np.float32(self.labels[i])


def balanced_threshold(labels, scores):
    """Threshold at which precision equals recall."""
    order = np.argsort(-scores)
    labels = labels[order] == 1
    tp = np.cumsum(labels)
    fp = np.cumsum(~labels)
    fn = labels.sum() - tp
    return float(scores[order][np.argmin(np.abs(fp - fn))])


def run_epoch(model, loader, device, criterion, optimizer=None):
    """One pass over `loader`; trains when an optimizer is given, scores when not."""
    training = optimizer is not None
    model.train(training)
    loss_sum, seen = 0.0, 0
    scores, labels = [], []
    with torch.set_grad_enabled(training):
        for images, target in loader:
            images = images.to(device)
            target = target.to(device).unsqueeze(1)
            out = model(images)
            loss = criterion(out, target)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(images)
            seen += len(images)
            if not training:
                scores.append(out.detach().cpu().numpy().ravel())
                labels.append(target.cpu().numpy().ravel())
    if training:
        return loss_sum / max(seen, 1), None, None
    return loss_sum / max(seen, 1), np.concatenate(scores), np.concatenate(labels)


def main():
    """Train one network and save a checkpoint and the history after every epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=("raw", "mod", "res"), default="raw")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.out or Path("runs") / args.representation
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    catalog = load_catalog(args.catalog)
    train_df, val_df, _ = group_split(catalog, seed=args.seed)
    train_df = attach_paths(train_df, args.data_root, args.representation)
    val_df = attach_paths(val_df, args.data_root, args.representation)

    train_loader = DataLoader(Cutouts(train_df), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(Cutouts(val_df), batch_size=args.batch_size)

    model = MergerCNN().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history, best_acc = [], -1.0
    for epoch in range(args.epochs):
        train_loss, _, _ = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, scores, labels = run_epoch(model, val_loader, device, criterion)
        accuracy = float(((scores >= 0.5) == (labels == 1)).mean())

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_accuracy": accuracy})
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        torch.save(model.state_dict(), out_dir / f"model_{epoch}.pth")
        if accuracy > best_acc:
            best_acc = accuracy
            threshold = balanced_threshold(labels, scores)
            (out_dir / "best.json").write_text(json.dumps(
                {"epoch": epoch, "val_accuracy": accuracy, "threshold": threshold,
                 "seed": args.seed},          # evaluate.py needs it to rebuild this split
                indent=2))
        print(f"epoch {epoch:2d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={accuracy:.4f}")


if __name__ == "__main__":
    main()
