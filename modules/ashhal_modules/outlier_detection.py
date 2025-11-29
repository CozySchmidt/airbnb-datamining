import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA


def load_and_preprocess():
    """
    Loads the preprocessed & scaled dataset and drops columns
    that should not drive outlier detection (targets / datetimes).
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, "../../dataset/df_scaled.csv")
    dataset_path = os.path.normpath(dataset_path)

    df = pd.read_csv(dataset_path)

    drop_columns = ["price", "service fee", "last review"]
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    print(f"Outlier-detection dataset shape: {df.shape}")
    return df


def get_lof_scores(
    df,
    n_neighbors=20,
    metric="euclidean",
    contamination="auto",
    pca_variance=None,
    random_state=42,
    ):
    """
    Fits LOF and returns a copy of df with lof_score and lof_label columns added.
    """
    X = df.values
    pca = None
    if pca_variance is not None:
        pca = PCA(n_components=pca_variance, random_state=random_state)
        X = pca.fit_transform(X)
        explained = pca.explained_variance_ratio_.sum()
        print(f"PCA before LOF: {X.shape[1]} components (explained var≈{explained:.2f})")

    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        metric=metric,
        contamination=contamination,
        novelty=False,
        n_jobs=-1,
    )
    labels = lof.fit_predict(X)
    scores = -lof.negative_outlier_factor_

    df_scored = df.copy()
    df_scored["lof_score"] = scores
    df_scored["lof_label"] = labels

    return df_scored, pca

def summarize_outliers(df_scored, top_n=10):
    n = len(df_scored)
    n_out = int((df_scored["lof_label"] == -1).sum())
    frac = n_out / n if n else 0.0
    print(f"LOF outliers labeled: {n_out}/{n} ({frac:.3%})")

    top = df_scored.sort_values("lof_score", ascending=False).head(top_n)
    print("\nTop outliers by LOF score:")
    return top


def visualize_outliers_pca2d(df_scored, sample_size=5000, random_state=42):
    """
    Projects to 2D with PCA (for plotting only) and highlights outliers.
    """
    if len(df_scored) > sample_size:
        df_plot = df_scored.sample(n=sample_size, random_state=random_state)
    else:
        df_plot = df_scored

    X = df_plot.drop(columns=["lof_score", "lof_label"]).values
    labels = df_plot["lof_label"].values

    pca = PCA(n_components=2, random_state=random_state)
    comps = pca.fit_transform(X)

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        x=comps[:, 0],
        y=comps[:, 1],
        hue=np.where(labels == -1, "Outlier", "Inlier"),
        style=np.where(labels == -1, "Outlier", "Inlier"),
        s=30,
        alpha=0.8,
    )
    plt.title("Local Outlier Factor — PCA(2D) projection")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.legend(title="")
    plt.tight_layout()
    plt.show()


def visualize_feature_scatter(df_scored, x, y, sample_size=10000, random_state=42):
    """
    Convenience scatter of two chosen features with outliers highlighted.
    Useful to see if LOF outliers are extreme in interpretable axes.
    """
    cols_needed = [x, y, "lof_label"]
    for c in cols_needed:
        if c not in df_scored.columns:
            raise ValueError(f"Column '{c}' not in dataframe.")

    if len(df_scored) > sample_size:
        df_plot = df_scored.sample(n=sample_size, random_state=random_state)
    else:
        df_plot = df_scored

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df_plot,
        x=x, y=y,
        hue=np.where(df_plot["lof_label"] == -1, "Outlier", "Inlier"),
        s=20, alpha=0.8
    )
    plt.title(f"LOF outliers on '{x}' vs '{y}'")
    plt.legend(title="")
    plt.tight_layout()
    plt.show()


def filter_outliers(df_scored, keep="inliers"):
    """
    Returns a filtered dataframe based on LOF labels.
    """
    if keep == "inliers":
        return df_scored[df_scored["lof_label"] == 1].copy()
    elif keep == "outliers":
        return df_scored[df_scored["lof_label"] == -1].copy()
    else:
        return df_scored.copy()
