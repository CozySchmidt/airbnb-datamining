import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)
from pathlib import Path


def load_and_prepare_classification_data():
    """
    Loads df_scaled.csv, creates binary price_bin for classification.
    Drops non-numeric column 'last review'.
    """
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()
    dataset_path = (base_dir / "../../dataset/df_scaled.csv").resolve()
    df = pd.read_csv(dataset_path)

    # Drop unusable columns
    if "last review" in df.columns:
        df = df.drop(columns=["last review"])

    # Create classification target: expensive vs not expensive
    threshold = df["price"].median()
    df["price_bin"] = (df["price"] >= threshold).astype(int)

    X = df.drop(columns=["price", "price_bin"])  # drop regression target, keep classification target
    y = df["price_bin"]

    return X, y


def train_random_forest(X, y, test_size=0.2, random_state=42):
    """
    Splits data, trains RandomForestClassifier, returns model and splits.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    """
    Computes accuracy, precision, recall, F1, and AUC.
    """
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1_score": f1_score(y_test, preds),
        "auc_roc": roc_auc_score(y_test, probs),
    }

    return metrics


def cross_validate_model(model, X, y, cv=5):
    """
    Performs cross-validation and returns mean accuracy.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    return scores


def plot_confusion(model, X_test, y_test):
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Expensive (0)", "Expensive (1)"],
                yticklabels=["Not Expensive (0)", "Expensive (1)"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


def plot_roc_curve(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, probs)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="Random Forest")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()

################### Hyperparameter Tuning ###################

from sklearn.model_selection import GridSearchCV

def tune_random_forest(X, y, cv=3, n_jobs=-1):
    """
    Performs Grid Search hyperparameter tuning for RandomForestClassifier.
    Returns best model and best params.
    """

    model = RandomForestClassifier(random_state=42)

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "bootstrap": [True, False]
    }

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=n_jobs,
        verbose=1
    )

    grid.fit(X, y)

    print("Best Params:", grid.best_params_)
    print("Best CV Score:", grid.best_score_)

    return grid.best_estimator_, grid.best_params_, grid.best_score_
