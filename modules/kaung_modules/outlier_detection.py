import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from IPython.display import display  # needed for summarize_outliers
from pathlib import Path


def load_and_preprocess():
    """
    Loads the preprocessed & scaled dataset and drops specific columns.

    We use the full dataset for outlier detection.
    """
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    dataset_path = (base_dir / "../../dataset/df_scaled.csv").resolve()
    df = pd.read_csv(dataset_path)

    # Drop columns that are not meant for modeling
    drop_columns = ["price", "service fee", "last review"]
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    print(f"Full dataset shape for outlier detection: {df.shape}")
    return df


def run_isolation_forest(df, contamination="auto", random_state=42):
    """
    Fits an Isolation Forest and returns a copy of df with:
      - 'outlier_flag' (0 = inlier, 1 = outlier)
      - 'anomaly_score' (lower = more anomalous)
    """
    X = df.values

    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,  # 'auto' lets model infer proportion
        random_state=random_state,
        n_jobs=-1,
    )

    # fit the model first
    iso.fit(X)

    # decision_function: higher scores = less abnormal
    scores = iso.decision_function(X)
    preds = iso.predict(X)  # 1 = inlier, -1 = outlier

    df_result = df.copy()
    df_result["anomaly_score"] = scores
    df_result["outlier_flag"] = (preds == -1).astype(int)

    outlier_count = df_result["outlier_flag"].sum()
    total = len(df_result)
    print(
        f"Detected {outlier_count} outliers out of {total} rows "
        f"({outlier_count / total:.2%})."
    )

    return df_result, iso


def visualize_outliers(df_result, sample_size=5000, random_state=42):
    """
    Uses PCA to project data to 2D and plots a scatterplot
    with outliers highlighted.

    - Blue = inliers
    - Red  = outliers
    """
    if "outlier_flag" not in df_result.columns:
        raise ValueError("DataFrame must contain an 'outlier_flag' column.")

    # For plotting only – subsample if dataset is huge
    if len(df_result) > sample_size:
        df_plot = df_result.sample(n=5000, random_state=random_state)
    else:
        df_plot = df_result

    X = df_plot.drop(columns=["outlier_flag", "anomaly_score"], errors="ignore").values
    flags = df_plot["outlier_flag"].values

    pca = PCA(n_components=2, random_state=random_state)
    components = pca.fit_transform(X)

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=components[:, 0],
        y=components[:, 1],
        hue=flags,
        palette={0: "tab:blue", 1: "tab:red"},
        style=flags,
        markers={0: "o", 1: "X"},
        alpha=0.7,
        s=40,
    )
    plt.title("Isolation Forest Outlier Detection (PCA Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Outlier Flag", labels=["Inlier (0)", "Outlier (1)"])
    plt.tight_layout()
    plt.show()


def summarize_outliers(df_result):
    """
    Prints a simple summary of outliers vs inliers.
    You can extend this in the notebook/report with more domain-specific analysis.
    """
    if "outlier_flag" not in df_result.columns:
        raise ValueError("DataFrame must contain an 'outlier_flag' column.")

    counts = df_result["outlier_flag"].value_counts().rename(
        index={0: "Inliers", 1: "Outliers"}
    )
    print("Outlier vs Inlier counts:")
    print(counts)

    proportion = df_result["outlier_flag"].mean()
    print(f"\nOutlier proportion: {proportion:.2%}")

    # Show some of the most extreme outliers (lowest anomaly_score)
    if "anomaly_score" in df_result.columns:
        print("\nTop 5 most anomalous points (lowest anomaly_score):")
        display(df_result.sort_values("anomaly_score").head(5))


def remove_outliers(df_result):
    """
    Returns a new DataFrame with outliers removed (outlier_flag == 0).
    Useful if you want to re-run clustering without outliers.
    """
    if "outlier_flag" not in df_result.columns:
        raise ValueError("DataFrame must contain an 'outlier_flag' column.")

    df_clean = df_result[df_result["outlier_flag"] == 0].drop(
        columns=["outlier_flag", "anomaly_score"], errors="ignore"
    )

    print(f"Cleaned dataset shape (outliers removed): {df_clean.shape}")
    return df_clean
