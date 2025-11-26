import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)


def load_and_preprocess():
    """
    Loads the preprocessed & scaled dataset and drops specific columns.

    Uses the full dataset (no sampling) for K-Means, since it scales well.
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, "../../dataset/df_scaled.csv")
    dataset_path = os.path.normpath(dataset_path)

    df = pd.read_csv(dataset_path)

    # Drop columns that are not intended for clustering
    drop_columns = ["price", "service fee", "price_bin", "last review"]
    df = df.drop(columns=[col for col in drop_columns if col in df.columns])

    print(f"Full dataset shape for clustering: {df.shape}")
    return df


def plot_elbow(df, k_range=range(2, 11), random_state=42):
    """
    Plots the K-Means elbow curve (k vs inertia) to help choose k.
    """
    X = df.values
    inertias = []

    for k in k_range:
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=random_state,
        )
        model.fit(X)
        inertias.append(model.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), inertias, marker="o")
    plt.xticks(list(k_range))
    plt.xlabel("Number of clusters k")
    plt.ylabel("Inertia (within-cluster SSE)")
    plt.title("K-Means Elbow Plot")
    plt.tight_layout()
    plt.show()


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

    Uses a sample for plotting only,
    but clustering itself is done on the full dataset.
    """
    if "Cluster" not in df_clustered.columns:
        raise ValueError("DataFrame must contain a 'Cluster' column.")

    # Sample only for visualization, not for training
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
    Calculates clustering quality metrics for the current clustering:

    - Silhouette Score
    - Calinski-Harabasz Index
    - Davies-Bouldin Index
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