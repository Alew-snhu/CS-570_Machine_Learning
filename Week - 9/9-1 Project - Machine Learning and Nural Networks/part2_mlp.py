"""
CS 570 Machine Learning - 9-1 Project, Part 2
Fully connected multilayer perceptron (MLP) neural network

Data : ProjectPartOneDataSet.csv (1,728 rows, 6 categorical features, 1 class)
Task : Multiclass classification of Class (unacc / acc / good / vgood)

Steps: one-hot preprocess -> stratified 60/20/20 train/validation/test split ->
baseline MLP trained epoch by epoch -> 60-configuration search scored on the
validation set -> retrain the winner and score the test set once.

Run:  python part2_mlp.py
"""

import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder

from common import (
    CATEGORIES, CLASS_ORDER, FEATURES, INK_SOFT, RANDOM_STATE, SERIES,
    SURFACE, TARGET,
    banner, confusion_figure, grouped_bars, load_data, plt, report, save,
    show_confusion, tidy,
)

# Hyperparameters chosen by hand, before any tuning. One hidden layer of 32 is
# roughly 1.5x the 21 inputs; Adam needs no hand-tuned learning rate schedule;
# alpha 1e-4 is a light L2 penalty that tuning can raise or lower.
BASELINE = dict(hidden_layer_sizes=(32,), activation="relu", solver="adam",
                alpha=1e-4, learning_rate_init=1e-3, batch_size=32)
MAX_EPOCHS = 400

SEARCH_SPACE = {
    "hidden_layer_sizes": [(16,), (32,), (64,), (64, 32), (128, 64)],
    "activation": ["relu", "tanh"],
    "alpha": [1e-4, 1e-3, 1e-2],
    "learning_rate_init": [1e-3, 1e-2],
}

CLASSES = np.arange(4)


def arch(sizes):
    return "-".join(map(str, sizes))


def preprocess():
    """One-hot the predictors; map the target to integers in severity order."""
    banner("STEP 1: PREPROCESSING FOR THE NEURAL NETWORK")
    df = load_data()

    # A dense layer multiplies each input by a learned weight, so an ordinal
    # code would force the network to treat a feature's levels as equally
    # spaced on one axis. One binary input per level removes that assumption.
    # No scaling follows: one-hot columns are already 0/1.
    X = OneHotEncoder(categories=CATEGORIES, sparse_output=False).fit_transform(df[FEATURES])

    # Mapped explicitly, not with LabelEncoder, which sorts labels
    # alphabetically and would silently scramble every per-class report.
    codes = {label: i for i, label in enumerate(CLASS_ORDER)}
    y = df[TARGET].map(codes).to_numpy()
    assert not pd.isna(y).any(), "unexpected class label in the data set"

    print(f"\n{df.shape[0]} rows, {int(df.isna().sum().sum())} missing values")
    print(f"One-hot feature matrix: {X.shape} (6 columns -> {X.shape[1]} binary inputs)")
    print(f"Target encoded as: {codes}")
    return X, y, df[TARGET].to_numpy()


def split(X, y, y_str):
    """Stratified 60/20/20, reusing Part 1's seed so the test rows are identical."""
    banner("STEP 2: TRAIN / VALIDATION / TEST SPLIT")
    index = np.arange(len(X))
    rest, test = train_test_split(index, test_size=0.20,
                                  random_state=RANDOM_STATE, stratify=y_str)
    train, val = train_test_split(rest, test_size=0.25,  # 0.25 of 80% = 20%
                                  random_state=RANDOM_STATE, stratify=y_str[rest])

    for name, idx in (("Training", train), ("Validation", val), ("Test", test)):
        print(f"  {name:<11}: {len(idx):>4} rows ({len(idx) / len(X):.0%})")
    print("\nClass proportions preserved by stratification (%):")
    print(pd.DataFrame({name: np.bincount(y[idx], minlength=4) / len(idx) * 100
                        for name, idx in (("train", train), ("validation", val),
                                          ("test", test))},
                       index=CLASS_ORDER).round(2).to_string())
    print("\nThe validation set selects hyperparameters; the test set is scored once.")
    return [(X[i], y[i]) for i in (train, val, test)]


def train_curve(X_train, y_train, X_val, y_val):
    """Train one epoch at a time so the learning curves can be recorded.

    partial_fit runs a single pass of mini-batch gradient descent, making the
    per-epoch behaviour visible instead of hidden inside one fit() call.
    """
    model = MLPClassifier(random_state=RANDOM_STATE, max_iter=1, warm_start=True,
                          **BASELINE)
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.partial_fit(X_train, y_train, classes=CLASSES)
        train_p, val_p = model.predict_proba(X_train), model.predict_proba(X_val)
        history.append({
            "epoch": epoch,
            "train_loss": log_loss(y_train, train_p, labels=CLASSES),
            "val_loss": log_loss(y_val, val_p, labels=CLASSES),
            "train_acc": accuracy_score(y_train, train_p.argmax(1)),
            "val_acc": accuracy_score(y_val, val_p.argmax(1)),
        })
    return model, pd.DataFrame(history)


def run_baseline(X_train, y_train, X_val, y_val):
    banner("STEP 3: BASELINE NEURAL NETWORK")
    print("\nInitial hyperparameters:")
    for key, value in BASELINE.items():
        print(f"  {key:<20} = {value}")
    print(f"  {'max epochs':<20} = {MAX_EPOCHS}")
    print("Output layer: 4 softmax units, cross-entropy loss.")

    start = time.time()
    model, history = train_curve(X_train, y_train, X_val, y_val)
    pred = model.predict(X_val)
    val_f1 = f1_score(y_val, pred, average="macro")
    last = history.iloc[-1]

    print(f"\nTrained {MAX_EPOCHS} epochs in {time.time() - start:.1f}s")
    print(f"Training accuracy   : {last['train_acc']:.4f}")
    print(f"Validation accuracy : {accuracy_score(y_val, pred):.4f}")
    print(f"Validation macro F1 : {val_f1:.4f}")
    print(f"Lowest validation loss {history['val_loss'].min():.4f} at epoch "
          f"{int(history['val_loss'].idxmin()) + 1}. It never turns back upward, so "
          f"this\nbaseline is not overfitting in the classic sense; the gap to "
          f"training accuracy\nis just {last['train_acc'] - last['val_acc']:.4f}. The "
          f"curves are flat from about epoch 100,\nwhich is why tuning switches on "
          f"early stopping.")
    return history, val_f1


def fig_learning_curves(history):
    """Change over epochs -> two line panels, one measure per axis (never dual)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5))
    panels = [("Cross-entropy loss", "Loss", "train_loss", "val_loss", "upper right"),
              ("Accuracy", "Accuracy", "train_acc", "val_acc", "lower right")]

    for ax, (title, ylabel, train_col, val_col, legend_loc) in zip(axes, panels):
        kind = "loss" if "loss" in train_col else "accuracy"
        ax.plot(history["epoch"], history[train_col], color=SERIES[0],
                linewidth=2, label=f"Training {kind}")
        ax.plot(history["epoch"], history[val_col], color=SERIES[1],
                linewidth=2, label=f"Validation {kind}")
        ax.set_title(title, fontsize=9, color=INK_SOFT, fontweight="normal")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(loc=legend_loc)
        tidy(ax, x_grid=True)

    # Mark where the curves flatten, not the global minimum: validation loss is
    # still inching down at the final epoch.
    axes[0].axvline(100, color=INK_SOFT, linestyle=":", linewidth=1.2)
    axes[0].annotate("flat from epoch 100", xy=(100, history["val_loss"].iloc[99]),
                     xytext=(10, 12), textcoords="offset points", fontsize=8,
                     color=INK_SOFT)
    axes[1].set_ylim(0.55, 1.02)

    fig.suptitle("Figure 5. Baseline MLP learning curves", fontsize=10,
                 fontweight="bold")
    save(fig, "fig5_mlp_learning_curves.png", rect=[0, 0, 1, 0.94])


def tune(X_train, y_train, X_val, y_val):
    banner("STEP 4: HYPERPARAMETER TUNING AGAINST THE VALIDATION SET")
    keys = list(SEARCH_SPACE)
    combos = list(product(*SEARCH_SPACE.values()))
    print(f"\nSearching {len(combos)} configurations:")
    for key in keys:
        print(f"  {key:<20} {SEARCH_SPACE[key]}")
    print("\nEach uses early stopping (10% internal split, patience 20) and is "
          "scored by\nmacro F1 on the validation set, for the same reason as Part 1.")

    start = time.time()
    rows = []
    for combo in combos:
        params = dict(zip(keys, combo))
        model = MLPClassifier(solver="adam", batch_size=BASELINE["batch_size"],
                              max_iter=600, early_stopping=True,
                              n_iter_no_change=20, validation_fraction=0.10,
                              random_state=RANDOM_STATE, **params)
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        rows.append({"architecture": arch(params["hidden_layer_sizes"]),
                     "activation": params["activation"],
                     "alpha": params["alpha"],
                     "lr": params["learning_rate_init"],
                     "epochs_run": model.n_iter_,
                     "val_acc": accuracy_score(y_val, pred),
                     "val_macro_f1": f1_score(y_val, pred, average="macro"),
                     "params": params})

    results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    fmt = lambda v: f"{v:.4f}"
    print(f"\nSearch finished in {time.time() - start:.1f}s")
    print("\n--- Top 10 configurations by validation macro F1 ---")
    print(results.drop(columns="params").head(10).to_string(index=False, float_format=fmt))

    best = results.iloc[0]
    print(f"\nBest: {best['params']}")
    print(f"  validation macro F1 = {best['val_macro_f1']:.4f}   "
          f"accuracy = {best['val_acc']:.4f}")

    print("\n--- Mean validation macro F1 by hyperparameter level ---")
    for col in ("architecture", "activation", "alpha", "lr"):
        means = results.groupby(col)["val_macro_f1"].mean().sort_values(ascending=False)
        print(f"  {col:<13}" + "   ".join(f"{k}={v:.4f}" for k, v in means.items()))
    return results, best


def fig_tuning_results(results):
    """Ranked magnitudes -> horizontal bars, top 10, zero-based and labeled."""
    top = results.head(10).iloc[::-1]
    labels = [f"{r.architecture} | {r.activation} | a={r.alpha:g} | lr={r.lr:g}"
              for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    bars = ax.barh(labels, top["val_macro_f1"], color=SERIES[0], height=0.62)
    bars[-1].set_color(SERIES[1])  # the selected configuration
    for rect, value in zip(bars, top["val_macro_f1"]):
        ax.text(value + 0.004, rect.get_y() + rect.get_height() / 2, f"{value:.4f}",
                va="center", fontsize=9, color=INK_SOFT)
    spread = top["val_macro_f1"].max() - top["val_macro_f1"].min()
    ax.set_title(f"Figure 6. Top 10 tuning configurations\n"
                 f"(all within {spread:.3f} macro F1; selected in orange)")
    ax.set_xlabel("Validation macro F1")
    ax.set_xlim(0, min(1.0, top["val_macro_f1"].max() * 1.12))
    tidy(ax, x_grid=True)
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", labelsize=9)
    save(fig, "fig6_mlp_tuning_results.png")


def fig_architecture_effect(results):
    """Effect of two hyperparameters -> grouped bars on one axis, all labeled."""
    pivot = (results.pivot_table(index="architecture", columns="activation",
                                 values="val_macro_f1", aggfunc="mean")
             .reindex(["16", "32", "64", "64-32", "128-64"]))
    x = np.arange(len(pivot))
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for slot, activation in enumerate(("relu", "tanh")):
        bars = ax.bar(x + (slot - 0.5) * 0.34, pivot[activation], 0.34,
                      color=SERIES[slot], label=activation,
                      edgecolor=SURFACE, linewidth=1.6)
        for rect in bars:
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008,
                    f"{rect.get_height():.3f}", ha="center", fontsize=8.5, color=INK_SOFT)
    ax.set_xticks(x, pivot.index)
    ax.set_xlabel("Hidden layer sizes")
    ax.set_ylabel("Mean validation macro F1")
    ax.set_ylim(0, 1.28)
    ax.set_title("Mean validation macro F1 by architecture and activation")
    ax.legend(loc="upper left", ncol=2)
    tidy(ax)
    save(fig, "supp_mlp_architecture_effect.png")


def main():
    banner("CS 570 - 9-1 PROJECT, PART 2: MULTILAYER PERCEPTRON")
    X, y, y_str = preprocess()
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split(X, y, y_str)

    history, baseline_f1 = run_baseline(X_train, y_train, X_val, y_val)
    fig_learning_curves(history)

    results, best = tune(X_train, y_train, X_val, y_val)
    fig_tuning_results(results)
    fig_architecture_effect(results)

    banner("STEP 5: FINAL NEURAL NETWORK - TEST SET EVALUATION")
    # Hyperparameters are fixed now, so training and validation data are pooled
    # to give the final network the same 1,382 rows the kNN model saw.
    X_full = np.vstack([X_train, X_val])
    y_full = np.concatenate([y_train, y_val])
    model = MLPClassifier(solver="adam", batch_size=BASELINE["batch_size"],
                          max_iter=600, early_stopping=True, n_iter_no_change=20,
                          validation_fraction=0.10, random_state=RANDOM_STATE,
                          **best["params"])
    model.fit(X_full, y_full)
    weights = sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_)
    print(f"\nRetrained on {len(X_full)} rows: converged in {model.n_iter_} epochs, "
          f"{weights} trainable parameters")

    pred = model.predict(X_test)
    acc, macro = report(y_test, pred, names=CLASS_ORDER)
    show_confusion(confusion_figure(y_test, pred,
                                    "Figure 7. Tuned MLP confusion matrix",
                                    "fig7_mlp_confusion_matrix.png"))

    # Part 1's test-set scores, on the identical 346 rows (same seed and split).
    knn_acc, knn_macro = 0.9595, 0.8923
    grouped_bars("Figure 8. kNN vs. the MLP", "fig8_model_comparison.png",
                 ("Tuned kNN (Part 1)", [knn_acc, knn_macro]),
                 ("Tuned MLP (Part 2)", [acc, macro]), figsize=(4.2, 2.7))

    print(f"\nTuning lifted validation macro F1 {baseline_f1:.4f} -> "
          f"{best['val_macro_f1']:.4f} ({(best['val_macro_f1'] - baseline_f1) * 100:+.2f} pts)")

    banner("PART 2 SUMMARY")
    print(f"Model           : MLPClassifier, 21 inputs -> "
          f"{arch(best['params']['hidden_layer_sizes'])} hidden -> 4 softmax outputs\n"
          f"Activation      : {best['params']['activation']}\n"
          f"Solver          : adam (cross-entropy loss, backpropagation)\n"
          f"L2 penalty      : {best['params']['alpha']}\n"
          f"Learning rate   : {best['params']['learning_rate_init']}\n"
          f"Split           : 60 / 20 / 20 stratified train / validation / test\n"
          f"Test accuracy   : {acc:.4f}\n"
          f"Test macro F1   : {macro:.4f}\n\n"
          f"Head to head on the same held-out test set:\n"
          f"  kNN  accuracy {knn_acc:.4f}   macro F1 {knn_macro:.4f}\n"
          f"  MLP  accuracy {acc:.4f}   macro F1 {macro:.4f}")


if __name__ == "__main__":
    main()
