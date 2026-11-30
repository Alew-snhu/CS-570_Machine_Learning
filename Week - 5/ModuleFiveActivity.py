# Module 5 - Data Exploration and Preprocessing for Linear Regression
# CS 570 Machine Learning
#
# Each step of the activity is a function; main() runs them in order.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OrdinalEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (required)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor

# Natural order of every column; low rank = low value. Class is ordinal too.
ORDER = {
    "Feature1": ["low", "med", "high", "vhigh"],
    "Feature2": ["low", "med", "high", "vhigh"],
    "Feature3": ["2", "3", "4", "5more"],
    "Feature4": ["2", "4", "more"],
    "Feature5": ["small", "med", "big"],
    "Feature6": ["low", "med", "high"],
    "Class": ["unacc", "acc", "good", "vgood"],
}
FEATURES = [c for c in ORDER if c != "Class"]

IMPUTERS = {
    "Zero Imputation": SimpleImputer(strategy="constant", fill_value=0),
    "Mean Imputation": SimpleImputer(strategy="mean"),
    "KNN Imputation": KNNImputer(),
    "Iterative Imputation": IterativeImputer(max_iter=10, random_state=42),
}


# ---------------------------------------------------------------- helpers

def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def get_score(frame, imputer=None):
    """Cross-validated negative MSE of a linear regression on `frame`."""
    X, y = frame.drop(columns=["Class"]), frame["Class"]
    estimator = LinearRegression() if imputer is None else make_pipeline(imputer, LinearRegression())
    scores = cross_val_score(estimator, X, y, scoring="neg_mean_squared_error", cv=4)
    return scores.mean(), scores.std()


def run(tag, action):
    """Run `action`, printing the reason it failed instead of raising."""
    try:
        action()
    except Exception as e:
        reason = next((l.strip() for l in str(e).splitlines() if l.strip()), "")
        print(f"{tag} -> {type(e).__name__}: {reason}")


# ---------------------------------------------------------------- steps

def load_data():
    """Step 1: load the CSV. dtype=object keeps missing values as real np.nan."""
    return pd.read_csv("Module5Dataset.csv.csv", dtype=object)


def explore(df):
    """Step 2: does the data contain NaN, and what type is it?"""
    banner("STEP 2: DATA EXPLORATION")

    print("\n--- Header and first 4 samples ---")
    print(df.head(4))

    print("\n--- Shape (samples, columns) ---")
    print(f"Samples: {df.shape[0]}   Columns: {df.shape[1]}   "
          f"Features: {len(FEATURES)}   Target: 1 (Class)")

    print("\n--- df.info() ---")
    df.info()

    print("\n--- df.describe() ---")
    print(df.describe(include="all"))

    missing = df.isna().sum()
    print("\n--- Missing values per column ---")
    print(pd.DataFrame({"missing": missing, "percent": (missing / len(df) * 100).round(2)}))
    print(f"\nTotal missing cells: {missing.sum()}")
    print(f"Complete rows (no NaN): {df.dropna().shape[0]} of {df.shape[0]}")

    # How many NaNs sit in each row? This drives the Step 3 baseline choice.
    print("\n--- Missing values per ROW ---")
    print(df[FEATURES].isna().sum(axis=1).value_counts().sort_index()
          .rename_axis("NaNs in row").to_frame("row count"))

    print("\n--- Unique values in each feature and class ---")
    for col in df.columns:
        values = sorted(df[col].dropna().unique())
        print(f"{col:9s} ({len(values)} unique): {values}")

    plot_raw_distributions(df)


def plot_raw_distributions(df):
    """Distribution of every raw categorical column, with NaN as its own bar."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.flat, df.columns):
        counts = df[col].value_counts(dropna=False).sort_index(key=lambda s: s.astype(str))
        ax.bar(["NaN" if pd.isna(i) else str(i) for i in counts.index], counts.values,
               color="steelblue")
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=45)
    axes.flat[-1].axis("off")
    fig.suptitle("Distribution of Raw Categorical Features (NaN included)", fontsize=14)
    plt.tight_layout()
    plt.savefig("fig1_raw_distributions.png", dpi=120)
    plt.show()


def score_before_transform(df):
    """Step 3: does the raw data work on linear regression? (No.)

    cross_val_score hides the real error behind "All the N fits failed", so each
    attempt is followed by a direct .fit that surfaces the underlying cause.
    """
    banner("STEP 3: SCORE THE MODEL BEFORE PREPROCESSING / IMPUTATION")

    print("\n--- Attempt 1: raw string DataFrame, no transform, no imputation ---")
    run("FAILED", lambda: get_score(df))
    print("\n--- Root cause (direct .fit on the raw data) ---")
    run("ROOT CAUSE", lambda: LinearRegression().fit(df[FEATURES], df["Class"]))


def transform(df):
    """Step 4: map every ordinal category to an integer rank.

    NaN is preserved so that Step 5 still has missing values to fill.
    """
    banner("STEP 4: TRANSFORM THE DATASET (ORDINAL ENCODING)")

    # np.nan must be listed as a category when explicit categories are supplied,
    # otherwise OrdinalEncoder rejects it as an unknown value.
    encoder = OrdinalEncoder(categories=[ORDER[c] + [np.nan] for c in FEATURES],
                             encoded_missing_value=np.nan)
    df_encoded = pd.DataFrame(encoder.fit_transform(df[FEATURES]), columns=FEATURES)
    df_encoded["Class"] = df["Class"].map({v: i for i, v in enumerate(ORDER["Class"])}).astype(float)

    print("\n--- Encoding map ---")
    for col, values in ORDER.items():
        print(f"{col:9s}: " + ", ".join(f"{v}->{i}" for i, v in enumerate(values)))

    print("\n--- First 4 samples after ordinal encoding ---")
    print(df_encoded.head(4))
    print(f"\nMissing values preserved after encoding: {df_encoded.isna().sum().sum()}")

    plot_correlation(df_encoded)

    print("\n--- Correlation with Class ---")
    print(df_encoded.corr()["Class"].sort_values(ascending=False).round(3))

    return df_encoded


def plot_correlation(df_encoded):
    """The correlation matrix is only computable now that every column is numeric."""
    plt.figure(figsize=(9, 7))
    sns.heatmap(df_encoded.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix After Ordinal Encoding (NaN pairwise-dropped)")
    plt.tight_layout()
    plt.savefig("fig2_correlation_encoded.png", dpi=120)
    plt.show()


def score_before_imputation(df_encoded):
    """Step 4 (continued): the encoded data still cannot be fit, so establish a floor.

    Returns the cross-validated scores of an intercept-only mean predictor.
    """
    print("\n--- Attempt 2: encoded numeric DataFrame, still contains NaN ---")
    run("FAILED", lambda: get_score(df_encoded))
    print("\n--- Root cause (direct .fit on the encoded data) ---")
    run("ROOT CAUSE", lambda: LinearRegression().fit(df_encoded[FEATURES], df_encoded["Class"]))

    # Listwise deletion is the usual fallback, but every row here holds exactly
    # one NaN, so it removes 100% of the samples and fails too.
    print("\n--- Attempt 3: encoded DataFrame with NaN rows dropped (listwise deletion) ---")
    kept = df_encoded.dropna()
    print(f"Rows retained: {kept.shape[0]} of {len(df_encoded)} "
          f"({kept.shape[0] / len(df_encoded) * 100:.1f}%) -- "
          f"{len(df_encoded) - kept.shape[0]} rows lost")
    run("FAILED", lambda: get_score(kept))

    # Nothing can be fit before imputation, so the only scoreable reference is an
    # intercept-only predictor. Its MSE equals the variance of Class and is the
    # floor every imputer must beat.
    print("\n--- Baseline: intercept-only mean predictor (uses no features) ---")
    baseline = cross_val_score(DummyRegressor(strategy="mean"), df_encoded[FEATURES],
                               df_encoded["Class"], scoring="neg_mean_squared_error", cv=4)
    print(f"Neg MSE: {baseline.mean():.4f}   STD: {baseline.std():.4f}")
    print(f"Variance of Class: {df_encoded['Class'].var():.4f}")
    return baseline


def compare_imputers(df_encoded, baseline):
    """Step 5: impute the missing values and score each imputer."""
    banner("STEP 5: IMPUTATION COMPARISON")

    labels = ["No Imputation\n(mean baseline)"]
    mses, stds = [baseline.mean()], [baseline.std()]
    for name, imputer in IMPUTERS.items():
        mse, std = get_score(df_encoded, imputer)
        labels.append(name)
        mses.append(mse)
        stds.append(std)
    mses, stds = np.array(mses), np.array(stds)

    results = pd.DataFrame({
        "Method": [l.replace("\n", " ") for l in labels],
        "Neg MSE (mean)": mses.round(4),
        "MSE": (-mses).round(4),
        "STD": stds.round(4),
    })
    print("\n--- Cross-validated results (cv=4, neg_mean_squared_error) ---")
    print(results.to_string(index=False))
    print(f"\nBest method: {results.loc[results['Neg MSE (mean)'].idxmax(), 'Method']}")

    return labels, mses, stds


def visualize_results(df_encoded, labels, mses, stds):
    """Step 6: visualize the data set after imputation and the resulting scores."""
    banner("STEP 6: POST-IMPUTATION VISUALIZATION")

    fig, axes = plt.subplots(len(IMPUTERS), len(FEATURES), figsize=(20, 12), sharex="col")
    for row, (name, imputer) in enumerate(IMPUTERS.items()):
        filled = pd.DataFrame(imputer.fit_transform(df_encoded), columns=df_encoded.columns)
        for col_i, col in enumerate(FEATURES):
            ax = axes[row, col_i]
            ax.hist(filled[col], bins=20, color="steelblue", edgecolor="white")
            if row == 0:
                ax.set_title(col)
            if col_i == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle("Feature Distributions After Imputation", fontsize=15)
    plt.tight_layout()
    plt.savefig("fig3_distributions_after_imputation.png", dpi=120)
    plt.show()

    print("\nNegative Mean Squared Errors (MSEs):", mses)
    print("Standard Deviations (STDs):", stds)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, mses, yerr=stds, capsize=5, color="steelblue")
    for bar, value in zip(bars, mses):
        plt.text(bar.get_x() + bar.get_width() * 0.78, value * 0.5, f"{value:.3f}",
                 ha="center", va="center", fontsize=10, color="white", weight="bold")
    plt.xlabel("Imputation Method")
    plt.ylabel("Negative Mean Squared Error")
    plt.title("Comparison of Imputation Methods (higher is better)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("fig4_imputation_comparison.png", dpi=120)
    plt.show()


def main():
    df = load_data()                                            # Step 1
    explore(df)                                                 # Step 2
    score_before_transform(df)                                  # Step 3
    df_encoded = transform(df)                                  # Step 4
    baseline = score_before_imputation(df_encoded)
    labels, mses, stds = compare_imputers(df_encoded, baseline)  # Step 5
    visualize_results(df_encoded, labels, mses, stds)            # Step 6


if __name__ == "__main__":
    main()
