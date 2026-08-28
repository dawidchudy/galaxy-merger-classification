"""Score the test split with a trained checkpoint and report the metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from data import CATALOG, DATA_ROOT, attach_paths, group_split, load_catalog, load_cutout, phase_of
from model import MergerCNN


def score_dataframe(df, checkpoint, batch_size=512):
    """Merger score for every row, in batches, from one saved checkpoint."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MergerCNN()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.to(device).eval()

    scores = np.empty(len(df))
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            chunk = df.iloc[start:start + batch_size]
            images = np.stack([load_cutout(p) for p in chunk["path"]])[:, None]
            out = model(torch.from_numpy(images).to(device)).cpu().numpy().ravel()
            scores[start:start + len(chunk)] = out
    return scores


def metrics_table(df, threshold):
    """Accuracy, precision, recall, F1 and AUC at one decision threshold."""
    labels = df["label"].to_numpy()
    scores = df["score"].to_numpy()
    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=np.nan
    )
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float((tp + tn) / len(labels)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "threshold": float(threshold),
    }


def recall_by_phase(df, threshold):
    """The same scoring, split by where each galaxy sits in its merger."""
    rows = []
    for phase in ("pre", "ongoing", "post"):
        mask = df.apply(phase_of, axis=1) == phase
        chunk = df.loc[mask]
        if chunk.empty:
            continue
        correct = ((chunk["score"] >= threshold) == (chunk["label"] == 1)).mean()
        rows.append({"phase": phase, "n": len(chunk), "fraction_correct": round(float(correct), 4)})
    return pd.DataFrame(rows)


def main():
    """Score one split with one checkpoint and print the metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=("raw", "mod", "res"), default="raw")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    # The split has to be the one the model was trained against, or the test set
    # is somebody else's training set. train.py records its seed next to the
    # checkpoint for exactly this.
    best_path = args.checkpoint.parent / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    seed = best.get("seed", 0)
    val_threshold = best.get("threshold", 0.5)
    if not best_path.exists():
        print(f"no {best_path}: assuming seed {seed} and threshold {val_threshold}")

    catalog = load_catalog(args.catalog)
    splits = dict(zip(("train", "val", "test"), group_split(catalog, seed=seed)))
    scored = attach_paths(splits[args.split], args.data_root, args.representation)

    scored["score"] = score_dataframe(scored, args.checkpoint)

    results_dir = args.out or Path("results")
    results_dir.mkdir(exist_ok=True)
    scores_file = results_dir / f"scores_{args.representation}_{args.split}.csv"
    scored[["ID", "label", "redshift", "time_before_merger", "time_after_merger",
            "is_pre", "is_ongoing", "is_post", "score"]].to_csv(scores_file, index=False)

    print(f"{args.split} split: {len(scored)} galaxies -> {scores_file}")
    print(json.dumps(metrics_table(scored, val_threshold), indent=2))
    print("\nrecall by merger stage:")
    print(recall_by_phase(scored, val_threshold).to_string(index=False))


if __name__ == "__main__":
    main()
