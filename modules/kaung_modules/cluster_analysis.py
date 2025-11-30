import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

from math import sqrt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from pathlib import Path


def load_and_preprocess():
    """
    Loads the preprocessed & scaled dataset and drops specific columns.

    Uses the full dataset (no sampling) for K-Means, since it scales well.
    """
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    dataset_path = (base_dir / "../../dataset/df_scaled.csv").resolve()
    df = pd.read_csv(dataset_path)

    drop_columns = ["price", "service fee", "last review"]
    df = df.drop(columns=[col for col in drop_columns if col in df.columns])

    print(f"Full dataset shape for clustering: {df.shape}")
    return df


def get_clusters(df, k=3, random_state=42):
    """
    Fits a K-Means model on the full dataset and adds a 'Cluster' column.
    """
    X = df.values

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=random_state,
    )
    labels = kmeans.fit_predict(X)

    df_clustered = df.copy()
    df_clustered["Cluster"] = labels

    print("Cluster sizes:\n", df_clustered["Cluster"].value_counts())
    return df_clustered, kmeans


def visualize_clusters(df_clustered, sample_size=5000, random_state=42):
    """
    Performs PCA and plots a 2D scatterplot colored by cluster labels.
    """
    if "Cluster" not in df_clustered.columns:
        raise ValueError("DataFrame must contain a 'Cluster' column.")

    if len(df_clustered) > sample_size:
        df_plot = df_clustered.sample(n=sample_size, random_state=random_state)
    else:
        df_plot = df_clustered

    X = df_plot.drop(columns=["Cluster"]).values
    labels = df_plot["Cluster"].values

    pca = PCA(n_components=2, random_state=random_state)
    components = pca.fit_transform(X)

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=components[:, 0],
        y=components[:, 1],
        hue=labels,
        palette="viridis",
        s=30,
        alpha=0.7,
    )
    plt.title("K-Means Clusters Visualized via PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.show()


def calculate_metrics(df_clustered):
    """
    Calculates clustering quality metrics for the current clustering.
    """
    if "Cluster" not in df_clustered.columns:
        raise ValueError("DataFrame must contain a 'Cluster' column.")

    X = df_clustered.drop(columns=["Cluster"]).values
    labels = df_clustered["Cluster"].values

    sil = silhouette_score(X, labels)
    ch = calinski_harabasz_score(X, labels)
    db = davies_bouldin_score(X, labels)

    print(f"Silhouette Score        : {sil:.3f}")
    print(f"Calinski-Harabasz Index : {ch:.1f}")
    print(f"Davies-Bouldin Index    : {db:.3f}")


def choose_k_by_silhouette(df, k_min=2, k_max=10, random_state=42):
    """
    Quickly selects the best k using silhouette score
    over a limited realistic k range (2–10).
    """
    X = df.values

    best_k = None
    best_sil = -1.0

    for k in range(k_min, k_max + 1):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=random_state,
        )
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        print(f"k={k}, Silhouette={sil:.3f}")

        if sil > best_sil:
            best_sil = sil
            best_k = k

    print(f"Best k={best_k} with Silhouette={best_sil:.3f}")
    return best_k
