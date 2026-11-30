"""
CS 570 Machine Learning - 9-1 Project, Part 1
Traditional machine learning algorithm: k-Nearest Neighbors (kNN)

Data : ProjectPartOneDataSet.csv (1,728 rows, 6 categorical features, 1 class)
Task : Multiclass classification of Class (unacc / acc / good / vgood)

Steps: explore -> preprocess (ordinal + scaling, vs. one-hot) -> stratified
80/20 split -> baseline kNN -> grid search with 5-fold CV -> evaluate.

Run:  python part1_knn.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

from common import (
    CATEGORIES, CLASS_ORDER, FEATURES, INK_SOFT, ORDER, RANDOM_STATE, SERIES,
    SURFACE, TARGET, banner, confusion_figure, grouped_bars, load_data, plt,
    report, save, show_confusion, tidy,
)

GRID = {
    "knn__n_neighbors": list(range(1, 31)),
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan", "chebyshev"],
}


def encoders():
    """Two competing encodings of the same categorical features.

    Ordinal keeps the known low-to-high ordering in 6 scaled dimensions;
    one-hot discards the ordering and spreads it over 21 binary columns.
    sparse_output=False matters: scikit-learn rejects the chebyshev metric on a
    sparse matrix, which would silently fail a third of the grid-search fits.
    """
    ordinal = ColumnTransformer([("e", OrdinalEncoder(categories=CATEGORIES), FEATURES)])
    onehot = ColumnTransformer(
        [("e", OneHotEncoder(categories=CATEGORIES, sparse_output=False), FEATURES)])
    return {
        "Ordinal + MinMax": Pipeline([("prep", ordinal), ("scale", MinMaxScaler())]),
        "One-hot": Pipeline([("prep", onehot)]),
    }


def explore(df):
    banner("STEP 1: DATA EXPLORATION")
    print(f"\n{df.head().to_string()}")
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns "
          f"({len(FEATURES)} features + 1 target), all dtype object")
    print(f"Missing values: {int(df.isna().sum().sum())}   "
          f"Duplicate rows: {int(df.duplicated().sum())}")

    for col, levels in ORDER.items():
        ok = "OK" if set(df[col]) == set(levels) else "MISMATCH"
        print(f"  {col}: {len(levels)} levels {levels}  [{ok}]")

    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    print("\n--- Class distribution ---")
    print(pd.DataFrame({"count": counts,
                        "percent": (counts / len(df) * 100).round(2)}).to_string())
    print(f"Imbalance ratio: {counts.max() / counts.min():.1f} : 1")
    # 4*4*4*3*3*3 = 1728, so the data is a complete factorial design.
    print(f"Possible combinations: {np.prod([len(v) for v in ORDER.values()])}"
          f"  |  rows present: {len(df)}")
    return counts


def fig_class_distribution(counts):
    """Single-series magnitude comparison -> plain bars, directly labeled."""
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    bars = ax.bar(counts.index, counts.values, color=SERIES[0], width=0.6)
    for rect, value in zip(bars, counts.values):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 18,
                f"{value}  ({value / counts.sum() * 100:.1f}%)",
                ha="center", va="bottom", fontsize=9, color=INK_SOFT)
    ax.set_title("Figure 1. Class distribution is imbalanced")
    ax.set_ylabel("Samples")
    ax.set_ylim(0, counts.max() * 1.18)
    tidy(ax)
    save(fig, "fig1_class_distribution.png")


def fig_feature_mix(df):
    """Composition within each feature level -> 100% stacked bars, small multiples.

    A surface-colored edge separates adjacent segments, and the legend names all
    four classes so identity is never carried by color alone.
    """
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 3.5), sharey=True)
    for ax, col in zip(axes.ravel(), FEATURES):
        share = (pd.crosstab(df[col], df[TARGET], normalize="index")
                 .reindex(index=ORDER[col], columns=CLASS_ORDER).fillna(0) * 100)
        bottom = np.zeros(len(share))
        for slot, cls in enumerate(CLASS_ORDER):
            ax.bar(share.index, share[cls], bottom=bottom, color=SERIES[slot],
                   width=0.65, label=cls if col == FEATURES[0] else None,
                   edgecolor=SURFACE, linewidth=1.6)
            bottom += share[cls].values
        ax.set_title(col, fontsize=9, color=INK_SOFT, fontweight="normal")
        ax.set_ylim(0, 100)
        tidy(ax)
    for row in range(2):
        axes[row, 0].set_ylabel("Share of samples (%)")

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=10)
    fig.suptitle("Figure 2. Class mix at each feature level", fontsize=11,
                 fontweight="bold", y=0.99)
    save(fig, "fig2_feature_class_mix.png", rect=[0, 0.05, 1, 0.96])


def fig_k_curve(search):
    """Change across an ordered parameter -> lines, two series, direct-labeled."""
    metric = search.best_params_["knn__metric"]
    best_k = search.best_params_["knn__n_neighbors"]
    cv = pd.DataFrame(search.cv_results_)
    cv = cv[cv["param_knn__metric"] == metric]

    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for slot, (weight, marker) in enumerate([("uniform", "o"), ("distance", "s")]):
        sub = cv[cv["param_knn__weights"] == weight].sort_values("param_knn__n_neighbors")
        ks = sub["param_knn__n_neighbors"].astype(int).values
        mean, std = sub["mean_test_score"].values, sub["std_test_score"].values
        ax.plot(ks, mean, color=SERIES[slot], linewidth=2, marker=marker,
                markersize=4, label=f"{weight} weights")
        ax.fill_between(ks, mean - std, mean + std, color=SERIES[slot],
                        alpha=0.12, linewidth=0)
        ax.annotate(weight, xy=(ks[-1], mean[-1]), xytext=(6, 0),
                    textcoords="offset points", color=SERIES[slot], fontsize=9,
                    va="center", fontweight="bold")

    ax.axvline(best_k, color=INK_SOFT, linestyle=":", linewidth=1.2)
    ax.annotate(f"selected k = {best_k}", xy=(best_k, ax.get_ylim()[1]),
                xytext=(6, -12), textcoords="offset points", fontsize=9,
                color=INK_SOFT)
    ax.set_title(f"Figure 3. Cross-validated macro F1 against k\n({metric} distance)")
    ax.set_xlabel("k (number of neighbors)")
    ax.set_ylabel("Mean CV macro F1")
    ax.set_xlim(0, 32)
    ax.legend(loc="lower left")
    tidy(ax, x_grid=True)
    save(fig, "fig3_k_tuning_curve.png")


def fig_metric_comparison(search):
    """Best macro F1 reached by each distance metric -> single-series bars."""
    best = (pd.DataFrame(search.cv_results_)
            .groupby("param_knn__metric")["mean_test_score"].max().sort_values())
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    bars = ax.barh(best.index.astype(str), best.values, color=SERIES[0], height=0.55)
    for rect, value in zip(bars, best.values):
        ax.text(value + 0.004, rect.get_y() + rect.get_height() / 2, f"{value:.4f}",
                va="center", fontsize=9, color=INK_SOFT)
    ax.set_title("Best CV macro F1 by distance metric")
    ax.set_xlabel("Mean CV macro F1")
    ax.set_xlim(0, min(1.0, best.max() * 1.15))
    tidy(ax, x_grid=True)
    ax.yaxis.grid(False)
    save(fig, "supp_metric_comparison.png")


def main():
    banner("CS 570 - 9-1 PROJECT, PART 1: k-NEAREST NEIGHBORS")
    df = load_data()
    counts = explore(df)
    fig_class_distribution(counts)
    fig_feature_mix(df)

    # Stratified split: 'good' and 'vgood' are each under 4% of the data, so a
    # plain random split could leave too few of them in either partition.
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.20,
        random_state=RANDOM_STATE, stratify=df[TARGET])

    banner("STEP 2: PREPROCESSING")
    # Scaling matters because kNN classifies by distance: a 4-level feature
    # (ranks 0-3) would otherwise outweigh a 3-level one (ranks 0-2) by 1.5x.
    # Both steps live inside the pipeline, so they refit on each CV fold and
    # never see the test data.
    for name, pipe in encoders().items():
        encoded = pipe.fit_transform(X_train)
        print(f"  {name:<18} -> shape {encoded.shape}, "
              f"range [{encoded.min():.2f}, {encoded.max():.2f}]")
    print(f"\nStratified split -> train {len(X_train)} rows, test {len(X_test)} rows")

    banner("STEP 3: BASELINE MODELS")
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    pred = dummy.predict(X_test)
    print(f"\nMajority class    : accuracy {accuracy_score(y_test, pred):.4f}  "
          f"macro F1 {f1_score(y_test, pred, average='macro'):.4f}")

    untuned = Pipeline([("prep", encoders()["Ordinal + MinMax"]),
                        ("knn", KNeighborsClassifier(n_neighbors=5))])
    untuned.fit(X_train, y_train)
    pred = untuned.predict(X_test)
    base_acc = accuracy_score(y_test, pred)
    base_f1 = f1_score(y_test, pred, average="macro")
    print(f"Untuned kNN (k=5) : accuracy {base_acc:.4f}  macro F1 {base_f1:.4f}")

    banner("STEP 4: GRID SEARCH WITH 5-FOLD CROSS-VALIDATION")
    # Macro F1, not accuracy: it weights the four classes equally, so a model
    # that ignores the two rare ones cannot win.
    print("\nk = 1..30 x {uniform, distance} x {euclidean, manhattan, chebyshev}"
          "\n= 180 candidates x 5 folds = 900 fits per encoding, scored by macro F1.\n")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = {}
    for name, prep in encoders().items():
        search = GridSearchCV(Pipeline([("prep", prep), ("knn", KNeighborsClassifier())]),
                              GRID, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        searches[name] = search
        params = {k.removeprefix("knn__"): v for k, v in search.best_params_.items()}
        print(f"  {name:<18} best CV macro F1 = {search.best_score_:.4f}  {params}")

    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name]
    print(f"\nSelected encoding: {best_name}")
    fig_k_curve(best)
    fig_metric_comparison(best)

    banner("STEP 5: FINAL EVALUATION ON THE HELD-OUT TEST SET")
    params = {k.removeprefix("knn__"): v for k, v in best.best_params_.items()}
    print(f"\nFinal model: kNN, {best_name} encoding, {params}")
    pred = best.best_estimator_.predict(X_test)
    acc, macro = report(y_test, pred, labels=CLASS_ORDER)

    show_confusion(confusion_figure(y_test, pred, "Figure 4. Tuned kNN confusion matrix",
                                    "fig4_knn_confusion_matrix.png", labels=CLASS_ORDER))
    grouped_bars("Optimization gain on the held-out test set",
                 "supp_knn_improvement.png",
                 ("Untuned kNN (k=5)", [base_acc, base_f1]),
                 ("Tuned kNN (grid search)", [acc, macro]))

    print(f"\nTuning changed accuracy {base_acc:.4f} -> {acc:.4f} "
          f"({(acc - base_acc) * 100:+.2f} pts) and macro F1 "
          f"{base_f1:.4f} -> {macro:.4f} ({(macro - base_f1) * 100:+.2f} pts)")

    banner("PART 1 SUMMARY")
    print(f"Algorithm       : kNN (scikit-learn KNeighborsClassifier)\n"
          f"Encoding        : {best_name}\n"
          f"Hyperparameters : {params}\n"
          f"Validation      : stratified 5-fold CV inside GridSearchCV\n"
          f"Test accuracy   : {acc:.4f}\n"
          f"Test macro F1   : {macro:.4f}")


if __name__ == "__main__":
    main()
