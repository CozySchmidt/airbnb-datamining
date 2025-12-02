import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Outliers libraries
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA


def load_data_for_outliers():
    """
    Loads dataset and drops the specific columns defined in your notebook.
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, '../../dataset/df_scaled.csv')
    clean_path = os.path.normpath(dataset_path)
    df = pd.read_csv(clean_path)
    df_sample = df.sample(n=5000, random_state=42)

    # Best features to measure "normal" behaviour
    features_to_keep = ['price', 'lat', 'long', 'availability 365', 'minimum nights']
    df_outliers = df_sample[features_to_keep].copy()

    return df_outliers

def detect_outliers(df, contamination=0.01):
    """
    Runs Elliptic Envelope algorithm. 
    """

    ell_envelope = EllipticEnvelope(contamination=contamination, random_state=42)
    df['Is_Outlier'] = ell_envelope.fit_predict(df)
    df['Outlier_Label'] = df['Is_Outlier'].map({1: 'Normal', -1: 'Outlier'})

    outliers = (df['Is_Outlier'] == -1).sum()
    print(f"Detection Complete. Found {outliers} outliers.")
    
    return df

def visualize_outliers(df):
    """
    Projects data to 2D using PCA and plots the Outliers in Red.
    """
    features = df.drop(columns=['Is_Outlier', 'Outlier_Label'])
    
    pca = PCA(n_components=2)
    df_pca = pca.fit_transform(features)
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        x=df_pca[:, 0], 
        y=df_pca[:, 1], 
        hue=df['Outlier_Label'], 
        palette={'Normal': 'lightgray', 'Outlier': 'red'}, # Highlight anomalies
        style=df['Outlier_Label'],
        markers={'Normal': 'o', 'Outlier': 'X'},
        s=60,
        alpha=0.8
    )
    plt.title("Outlier Detection Results (PCA Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(loc='upper right')
    plt.show()

def analyze_outliers(df):
    """
    Calculates the average values of Normal vs. Outlier listings.
    Returns the statistics dataframe.
    """
    numeric_cols = ['price', 'minimum nights', 'availability 365', 'lat', 'long']

    stats = df.groupby('Outlier_Label')[numeric_cols].mean()
    
    return stats