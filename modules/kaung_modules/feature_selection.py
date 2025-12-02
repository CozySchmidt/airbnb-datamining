import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from pathlib import Path


def load_and_preprocess(target_column="price"):
    """
    Loads df_scaled, separates features and target.
    Drops non-numeric columns (e.g., 'last review').

    NOTE: The user chooses the target column (default = price).
    """
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    dataset_path = (base_dir / "../../dataset/df_scaled.csv").resolve()
    df = pd.read_csv(dataset_path)

    # Remove non-numeric column(s)
    if "last review" in df.columns:
        df = df.drop(columns=["last review"])

    # Ensure target exists
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def run_lasso_feature_selection(X, y, alpha=0.01):
    """
    Fits Lasso Regression, returns:
    - selected feature names
    - the full coefficient list
    - the fitted model
    """
    # Standardize again to avoid mixed feature scales.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Fit model
    lasso = Lasso(alpha=alpha, random_state=42)
    lasso.fit(X_scaled, y)

    coef = lasso.coef_
    selected_mask = coef != 0
    selected_features = X.columns[selected_mask]

    print(f"Selected {len(selected_features)} features out of {len(X.columns)}.")
    return selected_features, coef, lasso


def visualize_coefficients(feature_names, coefficients):
    """
    Plots Lasso coefficients (non-zero only).
    """
    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coef": coefficients
    })

    # Keep only non-zero coefficients
    coef_df = coef_df[coef_df["coef"] != 0]
    coef_df = coef_df.sort_values(by="coef", key=np.abs, ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=coef_df,
        x="coef",
        y="feature",
        hue="feature",
        legend=False,
        palette="viridis"
    )
    plt.title("Lasso Feature Importance (Non-zero Coefficients)")
    plt.tight_layout()
    plt.show()


def evaluate_model(X, y):
    """
    Splits data, trains a linear model, returns RMSE.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Lasso(alpha=0.01, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse
