import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.stats import randint
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    RandomizedSearchCV,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# ---------------------------------------------------------------------
# Data Loading & Preparation
# ---------------------------------------------------------------------

def load_and_prepare_classification_data(random_state=42):
    """
    Loads df_scaled.csv, creates 3-class price_bin (Low/Med/High),
    removes leakage-prone columns (price, service fee, price_bin, last review),
    and returns the full dataset without sampling.
    """
    try:
        base_dir = Path(__file__).resolve().parent
    except NameError:
        base_dir = Path.cwd()

    dataset_path = (base_dir / "../../dataset/df_scaled.csv").resolve()
    df = pd.read_csv(dataset_path)

    # Create multi-class price bins
    df["price_bin"] = pd.qcut(
        df["price"],
        q=[0, 0.33, 0.66, 1.0],
        labels=["Low", "Med", "High"],
    )

    # Drop leakage/unrelated columns
    drop_cols = ["price", "service fee", "last review", "price_bin"]
    drop_cols = [c for c in drop_cols if c in df.columns]

    X = df.drop(columns=drop_cols)
    y = df["price_bin"]

    print(f"Features: {X.shape}, Target: {y.shape}")
    return X, y


# ---------------------------------------------------------------------
# Model Training
# ---------------------------------------------------------------------

def train_random_forest(X, y, test_size=0.2, random_state=42, rf_params=None):
    """
    Splits data and trains a RandomForestClassifier.
    Optionally accepts tuned hyperparameters via rf_params.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    base_params = {
        "n_estimators": 200,
        "max_depth": None,
        "random_state": random_state,
        "n_jobs": -1,
    }
    if rf_params is not None:
        base_params.update(rf_params)

    model = RandomForestClassifier(**base_params)
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def evaluate_model(model, X_test, y_test):
    """
    Computes accuracy, macro precision, recall, F1,
    and multi-class ROC AUC (one-vs-rest).
    """
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    classes = model.classes_
    y_test_bin = label_binarize(y_test, classes=classes)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision_macro": precision_score(
            y_test, preds, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, preds, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, preds, average="macro", zero_division=0
        ),
        "auc_roc_ovr": roc_auc_score(
            y_test_bin,
            probs,
            multi_class="ovr",
            average="macro",
        ),
    }

    return metrics


def cross_validate_model(model, X, y, cv=5):
    """
    Performs cross-validation and returns accuracy scores.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    return scores


# ---------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------

def plot_confusion(model, X_test, y_test):
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=model.classes_,
        yticklabels=model.classes_,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


def plot_roc_curve(model, X_test, y_test):
    """
    Multi-class ROC curve (one-vs-rest).
    """
    probs = model.predict_proba(X_test)
    classes = model.classes_
    y_test_bin = label_binarize(y_test, classes=classes)

    plt.figure(figsize=(7, 6))

    for i, class_label in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"Class: {class_label}")

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (One-vs-Rest)")
    plt.legend()
    plt.show()


# ---------------------------------------------------------------------
# Hyperparameter Tuning (Efficient Randomized Search on Sample)
# ---------------------------------------------------------------------

def tune_random_forest(
    X,
    y,
    n_iter=12,       # small, efficient search
    cv=3,            # 3-fold CV is enough
    n_jobs=2,        # safe parallelism for large datasets
    random_state=42,
):
    """
    Efficient hyperparameter tuning for RandomForestClassifier
    using RandomizedSearchCV on the FULL dataset.
    """

    model = RandomForestClassifier(random_state=random_state)

    # Efficient and reasonable search space
    param_distributions = {
        "n_estimators": randint(120, 251),      # moderate range of trees
        "max_depth": [10, 20, 30, None],        # deeper models allowed
        "min_samples_split": randint(2, 11),    # 2–10
        "min_samples_leaf": randint(1, 5),      # 1–4
        "max_features": ["sqrt", "log2"],       # common good settings
        "bootstrap": [True],                    # consistent with RF defaults
    }

    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=n_iter,          # number of random trials
        scoring="accuracy",
        cv=cv,
        n_jobs=n_jobs,          # keep low to avoid process crashes
        random_state=random_state,
        verbose=0               # no spam output
    )

    random_search.fit(X, y)

    print("Best Params:", random_search.best_params_)
    print("Best CV Score:", random_search.best_score_)

    return random_search.best_params_, random_search.best_score_

