"""Every figure in the README, drawn from the run histories and the score tables.

    python train.py --representation raw     # and mod, and res
    python evaluate.py --representation raw --checkpoint runs/raw/model_14.pth
    python plots.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from data import REDSHIFT_BINS

LABELS = {"raw": "CNN1 (raw image)", "mod": "CNN2 (Sersic model)", "res": "CNN3 (residual)"}
COLORS = {"raw": "tab:blue", "mod": "tab:green", "res": "tab:red"}
STYLES = {"raw": "-", "mod": "--", "res": ":"}
MARKERS = {"raw": "o", "mod": "s", "res": "^"}
REPRESENTATIONS = ("raw", "mod", "res")


def threshold_for(rep, runs):
    """The precision-equals-recall threshold chosen on the validation split."""
    best = Path(runs) / rep / "best.json"
    return json.loads(best.read_text()).get("threshold", 0.5) if best.exists() else 0.5


def load_scores(results_dir, split="test"):
    """The scored test split of each network that has one, keyed by representation."""
    frames = {}
    for rep in REPRESENTATIONS:
        path = Path(results_dir) / f"scores_{rep}_{split}.csv"
        if path.exists():
            frames[rep] = pd.read_csv(path)
    return frames


def binomial_error(fraction, n):
    """Standard error of a fraction estimated from n independent trials."""
    n = np.maximum(np.asarray(n, dtype=float), 1.0)
    return np.sqrt(np.clip(fraction * (1.0 - fraction), 0.0, None) / n)


def epoch_selection(runs, out):
    """Validation accuracy at every checkpoint, with the epoch that was kept."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    drawn = False
    for rep in REPRESENTATIONS:
        history = Path(runs) / rep / "history.csv"
        if not history.exists():
            continue
        df = pd.read_csv(history)
        ax.plot(df["epoch"], df["val_accuracy"], STYLES[rep], color=COLORS[rep], label=LABELS[rep])
        best = df.loc[df["val_accuracy"].idxmax()]
        ax.plot(best["epoch"], best["val_accuracy"], MARKERS[rep], color=COLORS[rep],
                markersize=11, markeredgecolor="black", zorder=5)
        drawn = True
    if not drawn:
        return plt.close(fig)
    ax.set(xlabel="epoch", ylabel="validation accuracy",
           title="Epoch selection: every checkpoint scored on the validation split")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def three_way_comparison(frames, runs, out):
    """ROC curves beside the metrics each network reaches at its own threshold."""
    if not frames:
        return
    fig, (roc_ax, bar_ax) = plt.subplots(1, 2, figsize=(11, 4.6))

    for rep, df in frames.items():
        fpr, tpr, _ = roc_curve(df["label"], df["score"])
        auc = roc_auc_score(df["label"], df["score"])
        roc_ax.plot(fpr, tpr, STYLES[rep], color=COLORS[rep],
                    label=f"{LABELS[rep]} - AUC {auc:.3f}")
    roc_ax.plot([0, 1], [0, 1], "-.", color="grey", lw=0.9, label="random")
    roc_ax.set(xlabel="false positive rate", ylabel="true positive rate",
               title="ROC on the held-out test split")
    roc_ax.grid(alpha=0.3)
    roc_ax.legend(loc="lower right", fontsize=8)

    names = ["accuracy", "precision", "recall", "F1", "AUC"]
    width = 0.8 / max(len(frames), 1)
    for offset, (rep, df) in enumerate(frames.items()):
        truth, score = df["label"].to_numpy(), df["score"].to_numpy()
        predicted = (score >= threshold_for(rep, runs)).astype(int)
        tp = int(((predicted == 1) & (truth == 1)).sum())
        fp = int(((predicted == 1) & (truth == 0)).sum())
        fn = int(((predicted == 0) & (truth == 1)).sum())
        precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        values = [
            float((predicted == truth).mean()), precision, recall,
            2 * precision * recall / max(precision + recall, 1e-9),
            roc_auc_score(truth, score),
        ]
        positions = np.arange(len(names)) + offset * width - 0.4 + width / 2
        bar_ax.bar(positions, values, width, color=COLORS[rep], label=LABELS[rep])
        for x, value in zip(positions, values):
            bar_ax.text(x, value + 0.004, f"{value:.3f}", ha="center", fontsize=7)
    bar_ax.set(xticks=np.arange(len(names)), xticklabels=names, ylabel="score", ylim=(0.5, 0.9),
               title="Metrics at each network's precision = recall threshold")
    bar_ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def performance_by_stage(frames, runs, out):
    """Accuracy against redshift, and mergers recovered against time from coalescence."""
    if not frames:
        return
    fig, (z_ax, t_ax) = plt.subplots(1, 2, figsize=(11, 4.6))
    time_edges = np.arange(-0.8, 0.31, 0.1)

    for rep, df in frames.items():
        correct = ((df["score"] >= threshold_for(rep, runs)) == (df["label"] == 1)).to_numpy()

        if "redshift" in df:
            centres, fractions, errors = [], [], []
            for low, high in zip(REDSHIFT_BINS[:-1], REDSHIFT_BINS[1:]):
                chunk = correct[(df["redshift"] >= low) & (df["redshift"] < high)]
                if chunk.size:
                    centres.append((low + high) / 2)
                    fractions.append(chunk.mean())
                    errors.append(binomial_error(chunk.mean(), chunk.size))
            z_ax.errorbar(centres, fractions, yerr=errors, fmt=MARKERS[rep] + STYLES[rep],
                          color=COLORS[rep], capsize=3, label=LABELS[rep])

        mergers = df[df["label"] == 1]
        if len(mergers):
            when = np.where(mergers["time_after_merger"] != -999.0,
                            mergers["time_after_merger"], mergers["time_before_merger"])
            recovered = (mergers["score"] >= threshold_for(rep, runs)).to_numpy()
            centres, fractions, errors = [], [], []
            for low, high in zip(time_edges[:-1], time_edges[1:]):
                chunk = recovered[(when >= low) & (when < high)]
                if chunk.size:
                    centres.append((low + high) / 2)
                    fractions.append(chunk.mean())
                    errors.append(binomial_error(chunk.mean(), chunk.size))
            t_ax.errorbar(centres, fractions, yerr=errors, fmt=MARKERS[rep] + STYLES[rep],
                          color=COLORS[rep], capsize=3, label=LABELS[rep])

    z_ax.set(xlabel="redshift", ylabel="accuracy",
             title="Accuracy falls with redshift as resolution drops")
    t_ax.axvline(0.0, color="grey", ls="-.", lw=0.9)
    t_ax.set(xlabel="time from coalescence [Gyr]", ylabel="fraction of mergers recovered",
             title="Before coalescence (left) and after (right)")
    for ax in (z_ax, t_ax):
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    """Draw whichever figures the available runs and score tables can support."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    frames = load_scores(args.results)
    if not frames:
        print(f"no scores_*_test.csv under {args.results}; run evaluate.py first")

    epoch_selection(args.runs, args.out / "epoch-selection.png")
    three_way_comparison(frames, args.runs, args.out / "three-way-comparison.png")
    performance_by_stage(frames, args.runs, args.out / "performance-by-stage.png")
    for name in ("epoch-selection", "three-way-comparison", "performance-by-stage"):
        path = args.out / f"{name}.png"
        print(f"{'wrote' if path.exists() else 'skipped'} {path}")


if __name__ == "__main__":
    main()
