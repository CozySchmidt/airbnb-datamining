import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LassoCV, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# ---------------------------------------------
# Load and preprocess data
# ---------------------------------------------
def load_and_preprocess(target_column="price"):
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    dataset_path = (base_dir / "../../dataset/df_scaled.csv").resolve()
    df = pd.read_csv(dataset_path)
 
    if "last review" in df.columns:
        df = df.drop(columns=["last review"])

    # Drop leakage column when predicting price
    if target_column == "price" and "service fee" in df.columns:
        df = df.drop(columns=["service fee"])

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y

# ---------------------------------------------
# Lasso Feature Selection with LassoCV
# ---------------------------------------------
def run_lasso_feature_selection(X, y, alphas=None, cv=3):
    # Alpha grid if none provided
    if alphas is None:
        alphas = np.logspace(-4, 0, 20)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lasso_cv = LassoCV(alphas=alphas, cv=cv, random_state=42)
    lasso_cv.fit(X_scaled, y)

    coef = lasso_cv.coef_
    selected_features = X.columns[coef != 0]

    print(f"Chosen alpha: {lasso_cv.alpha_:.6f}")
    print(f"Selected {len(selected_features)} features out of {len(X.columns)}.")

    return selected_features, coef, lasso_cv, scaler

# ---------------------------------------------
# Visualize non-zero Lasso coefficients
# ---------------------------------------------
def visualize_coefficients(feature_names, coefficients):
    df_coef = pd.DataFrame({"feature": feature_names, "coef": coefficients})
    df_coef = df_coef[df_coef["coef"] != 0]

    if df_coef.empty:
        print("No non-zero coefficients to plot.")
        return

    df_coef = df_coef.sort_values(by="coef", key=np.abs, ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_coef,
        x="coef",
        y="feature",
        hue="feature",
        legend=False,
    )
    plt.title("Lasso Feature Importance")
    plt.tight_layout()
    plt.show()

# ---------------------------------------------
# Evaluate Lasso regression model (RMSE)
# ---------------------------------------------
def evaluate_model(X, y, alpha=0.001):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Lasso(alpha=alpha, random_state=42)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse
