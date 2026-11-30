"""
CS 570 Machine Learning - 9-1 Project
Shared configuration, data loading, and plotting helpers used by both
part1_knn.py and part2_mlp.py.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to file; no interactive window needed

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "ProjectPartOneDataSet.csv"
RANDOM_STATE = 42

TARGET = "Class"
CLASS_ORDER = ["unacc", "acc", "good", "vgood"]

# Every predictor is ORDINAL: the levels have a meaningful low-to-high order, so
# the categories are declared explicitly instead of left to alphabetical sorting
# (which would otherwise rank "high" before "low").
ORDER = {
    "Feature1": ["low", "med", "high", "vhigh"],
    "Feature2": ["low", "med", "high", "vhigh"],
    "Feature3": ["2", "3", "4", "5more"],
    "Feature4": ["2", "4", "more"],
    "Feature5": ["small", "med", "big"],
    "Feature6": ["low", "med", "high"],
}
FEATURES = list(ORDER)
CATEGORIES = [ORDER[c] for c in FEATURES]

# ---------------------------------------------------------------- figure style
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed slot order
INK, INK_SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#dedcd6", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_SOFT, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK,
    "font.size": 8.5, "legend.frameon": False, "figure.dpi": 130,
})


def load_data():
    """Read the CSV with readable column names, every value a trimmed string."""
    rename = {f"feat{i}": f"Feature{i}" for i in range(1, 7)} | {"class": TARGET}
    df = pd.read_csv(DATA_FILE).rename(columns=rename)
    return df.apply(lambda col: col.astype(str).str.strip())


def banner(text):
    print(f"\n{'=' * 74}\n{text}\n{'=' * 74}")


def tidy(ax, x_grid=False):
    """Push the axes furniture into the background so the data reads first."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(x_grid)


def save(fig, filename, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(HERE / filename)
    plt.close(fig)
    print(f"[figure] {filename}")


def label_bars(ax, bars, fmt="{:.3f}", pad=0.012):
    """Direct value labels, so a near-flat bar chart is still readable."""
    for rect in bars:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + pad,
                fmt.format(rect.get_height()), ha="center", fontsize=9,
                color=INK_SOFT)


def grouped_bars(title, filename, left, right, figsize=(4.4, 2.9)):
    """Two models x (accuracy, macro F1) -> grouped bars on one shared axis."""
    x = [0, 1]
    fig, ax = plt.subplots(figsize=figsize)
    for offset, (name, vals), color in ((-0.17, left, SERIES[0]),
                                        (0.17, right, SERIES[1])):
        bars = ax.bar([i + offset for i in x], vals, 0.34, color=color,
                      label=name, edgecolor=SURFACE, linewidth=1.6)
        label_bars(ax, bars)
    ax.set_xticks(x, ["Accuracy", "Macro F1"])
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("Score on the held-out test set")
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=2)
    tidy(ax)
    save(fig, filename)


def confusion_figure(y_true, y_pred, title, filename, labels=None):
    """Magnitude on a grid -> single-hue sequential heatmap, every cell labeled."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_ORDER).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(title=title, xlabel="Predicted class", ylabel="True class")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, filename)
    return cm


def report(y_true, y_pred, labels=None, names=None):
    """Print the standard metric block and return (accuracy, macro F1)."""
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    print(f"\nAccuracy    : {acc:.4f}")
    print(f"Macro F1    : {macro:.4f}")
    print(f"Weighted F1 : {f1_score(y_true, y_pred, average='weighted'):.4f}")
    print("\n--- Per-class report ---")
    print(classification_report(y_true, y_pred, labels=labels,
                                target_names=names, digits=4, zero_division=0))
    return acc, macro


def show_confusion(cm):
    print("--- Confusion matrix (rows = true, cols = predicted) ---")
    print(pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_string())
