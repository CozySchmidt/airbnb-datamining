import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE


def load_and_preprocess():
    """
    Loads the preprocessed & scaled dataset and drops columns
    that must not be used for clustering.
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, "../../dataset/df_scaled.csv")
    dataset_path = os.path.normpath(dataset_path)

    df = pd.read_csv(dataset_path)

    drop_columns = ["price", "service fee", "last review"]
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    print(f"Full dataset shape for clustering: {df.shape}")
    return df


def plot_knn_distance(df, k=20, sample=20000, pca_variance=None, random_state=42):
    """
    Plots the sorted distance to the k-th nearest neighbor.
    """
    X = df.values

    if pca_variance is not None:
        pca = PCA(n_components=pca_variance, random_state=random_state)
        X = pca.fit_transform(X)
        print(f"PCA before kNN curve: {X.shape[1]} components "
              f"(explained var≈{pca.explained_variance_ratio_.sum():.2f})")

    if sample is not None and len(X) > sample:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), size=sample, replace=False)
        X_use = X[idx]
        print(f"kNN curve using subsample of {len(X_use)}")
    else:
        X_use = X

    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_use)
    dists, _ = nn.kneighbors(X_use)
    kth = dists[:, -1]
    curve = np.sort(kth)[::-1]

    plt.figure(figsize=(8, 5))
    plt.plot(curve)
    plt.title(f"k-distance curve (k={k})")
    plt.xlabel("Points (sorted)"); plt.ylabel("k-distance")
    plt.tight_layout()
    plt.show()


def get_dbscan_clusters(
    df, eps=1.5, min_samples=20, metric="euclidean",
    pca_variance=None, random_state=42
):
    """
    Fits DBSCAN on the dataset.
    Optionally reduces dimensionality with PCA before clustering
    to make densities meaningful in high dimension.
    """
    X = df.values
    if pca_variance is not None:
        pca = PCA(n_components=pca_variance, random_state=random_state)
        X = pca.fit_transform(X)
        print(f"PCA before DBSCAN: {X.shape[1]} components "
              f"(explained var≈{pca.explained_variance_ratio_.sum():.2f})")

    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1)
    labels = model.fit_predict(X)

    df_clustered = df.copy()
    df_clustered["Cluster"] = labels

    vc = df_clustered["Cluster"].value_counts().sort_index()
    print("Cluster sizes (incl. -1 noise):\n", vc)
    return df_clustered, model, X


def visualize_clusters(df_clustered, sample_size=5000, method="pca", random_state=42):
    """
    Projects features to 2D and plots a scatter colored by DBSCAN labels.
    """
    if len(df_clustered) > sample_size:
        df_plot = df_clustered.sample(n=sample_size, random_state=random_state)
    else:
        df_plot = df_clustered

    X = df_plot.drop(columns=["Cluster"]).values
    labels = df_plot["Cluster"].values

    if method.lower() == "pca":
        proj = PCA(n_components=2, random_state=random_state).fit_transform(X)
        title = "DBSCAN clusters (PCA 2D)"
    elif method.lower() == "tsne":
        proj = TSNE(
            n_components=2, perplexity=30, learning_rate="auto",
            init="pca", random_state=random_state
        ).fit_transform(X)
        title = "DBSCAN clusters (t-SNE 2D)"
    else:
        raise ValueError("method must be 'pca' or 'tsne'")

    palette = "tab20"
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=proj[:, 0], y=proj[:, 1],
        hue=labels, palette=palette, s=25, alpha=0.7, linewidth=0
    )
    plt.title(title)
    plt.xlabel("Component 1"); plt.ylabel("Component 2")
    plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def calculate_metrics(df_clustered):
    """
    Calculates Silhouette, Calinski–Harabasz, and Davies–Bouldin on NON-noise points.
    """
    mask = df_clustered["Cluster"] != -1
    kept = df_clustered.loc[mask]
    n_clusters = kept["Cluster"].nunique()
    noise_frac = 1 - mask.mean()

    print(f"Noise fraction: {noise_frac:.3f}")
    print(f"Clusters found (excluding noise): {n_clusters}")

    if n_clusters < 2 or len(kept) < 10:
        print("Not enough clusters/non-noise points for metrics. (Silhouette/CH/DB = N/A)")
        return

    X = kept.drop(columns=["Cluster"]).values
    labels = kept["Cluster"].values

    sil = silhouette_score(X, labels)
    ch = calinski_harabasz_score(X, labels)
    db = davies_bouldin_score(X, labels)

    print(f"Silhouette Score        : {sil:.3f}")
    print(f"Calinski-Harabasz Index : {ch:.1f}")
    print(f"Davies-Bouldin Index    : {db:.3f}")
