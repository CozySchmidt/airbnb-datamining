import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_regression

def load_data_for_selection(active_only=True):
    """
        Loads dataset and drops the specific columns defined in your notebook.
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, '../../dataset/df_scaled.csv')
    clean_path = os.path.normpath(dataset_path)
    df = pd.read_csv(clean_path)

    #Make sure to sample only from active listings in length df_sample
    n_samples = min(5000, len(df))
    df_sample = df.sample(n=n_samples)

    return df_sample

def compute_mutual_information(df):
    """
    Calculates Mutual Information between all features and the target.
    Returns a sorted dataframe of feature importance scores.
    """

    #Separate features and target
    features = df.drop(columns=['price', 'service fee'])
    target = df['price']

    #Turn date string of 'last review' into day integer
    if 'last review' in features.columns:
        features['last review'] = pd.to_datetime(features['last review'], errors='coerce')
        max_date = features['last review'].max()
        features['days_since_review'] = (max_date - features['last review']).dt.days
        features['days_since_review'] = features['days_since_review'].fillna(features['days_since_review'].median())
    
    features = features.drop(columns=['last review'])
    mi_scores = mutual_info_regression(features, target)

    mi_df = pd.DataFrame({
        'Feature': features.columns,
        'MI_Score': mi_scores})

    return mi_df.sort_values(by='MI_Score', ascending=False).reset_index(drop=True)

def plot_feature_importance(mi_df, top_features=20):
    """
    Plots the top features based on Mutual Information score.
    """
    plt.figure(figsize=(12, 8))
    
    # Select top N
    data_to_plot = mi_df.head(top_features)
    
    sns.barplot(x='MI_Score', y='Feature', data=data_to_plot, palette='viridis')
    plt.title(f"Top {top_features} Features by Mutual Information")
    plt.xlabel("Mutual Information Score")
    plt.ylabel("Feature")
    plt.show()

def get_top_features_list(mi_df, top_features=10):
    """
    Returns a simple list of the top feature names.
    """
    return mi_df['Feature'].head(top_features).tolist()