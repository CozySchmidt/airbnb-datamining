import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns


# Clustering libraries
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def load_and_preprocess():
    """
    Loads dataset and drops the specific columns defined in your notebook.
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, '../../dataset/df_scaled.csv')
    clean_path = os.path.normpath(dataset_path)
    df = pd.read_csv(clean_path)
    df_sample = df.sample(n=5000, random_state=42)

    drop_columns = ['price', 'service fee', 'price_bin', 'last review']
    df_sample = df_sample.drop(columns=[column for column in drop_columns if column in df_sample.columns])

    print(f"Sampling shape for clustering: {df_sample.shape}")
    return df_sample

def plot_dendrogram(df_sample):
    """
    Calculates linkage and plots the dendrogram.
    """
    hierarchical_algo = linkage(df_sample, method='ward')
    plt.figure(figsize=(15, 7))
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Cluster Size")
    plt.ylabel("Distance")
    
    dendrogram(
        hierarchical_algo,
        truncate_mode='level',
        p=5,
        leaf_rotation=90.,
        leaf_font_size=10.,
        show_contracted=True
    )
    plt.show()
    return hierarchical_algo

def get_clusters(df_sample, k=3):
    """
    Fits the AgglomerativeClustering model and adds 'cluster' column.
    """
    clustering = AgglomerativeClustering(n_clusters=k, linkage='ward')
    cluster_labels = clustering.fit_predict(df_sample)

    df_sample['Cluster'] = cluster_labels
    print(f"Cluster sizes:\n{df_sample['Cluster'].value_counts()}")
    
    return df_sample

def visualize_clusters(df_sample):
    """
    Performs PCA and plots the scatterplot using your exact parameters.
    """
    
    pca = PCA(n_components=2)
    features = df_sample.drop(columns=['Cluster'])
    df_sample_pca = pca.fit_transform(features)

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=df_sample_pca[:, 0], 
        y=df_sample_pca[:, 1], 
        hue=df_sample['Cluster'], 
        palette='viridis', 
        s=50, 
        alpha=0.7
    )
    plt.title('Hierarchical Clusters Visualized via PCA')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title='Cluster')
    plt.show()

def calculate_metrics(df_sample):
    """
    Calculates Silhouette Score.
    """
    labels = df_sample['Cluster']
    features = df_sample.drop(columns=['Cluster'])
    
    score = silhouette_score(features, labels)
    print(f"Silhouette Score: {score:.3f}")