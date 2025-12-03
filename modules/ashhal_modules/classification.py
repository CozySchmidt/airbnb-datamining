import os
from typing import Tuple, List, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate, RandomizedSearchCV
from scipy.stats import loguniform
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, classification_report,
)

from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV


EXCLUDE_COLS = ["price", "service fee", "last review", "price_bin"]

def load_and_prepare(
    dataset_rel_path: str = "../../dataset/df_scaled.csv",
    q = (0.0, 0.33, 0.66, 1.0),
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]]:
    """
    Loads scaled dataset, builds 3-class price_bin target
    """
    this_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.normpath(os.path.join(this_dir, dataset_rel_path))
    df = pd.read_csv(path)

    df = df[df["price"].notna()].copy()
    df["price_bin"] = pd.qcut(df["price"], q=q, labels=["Low", "Med", "High"], duplicates="drop")

    X = df.drop(columns=[c for c in EXCLUDE_COLS if c in df.columns])
    feature_names = list(X.columns)

    le = LabelEncoder()
    y = le.fit_transform(df["price_bin"].values)
    class_names = list(le.classes_)

    print(f"SVM dataset: X={X.shape}, y={y.shape} (classes={class_names})")
    return X, y, feature_names, class_names


def split_xy(
    X: pd.DataFrame, y: np.ndarray,
    test_size: float = 0.2, random_state: int = 42,
):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def make_svm(
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str | float = "scale",
    probability: bool = True,
    random_state: int = 42,
):
    """
    Returns an SVM classifier.
    """
    if kernel == "linear":
        base = LinearSVC(C=C, dual="auto", max_iter=5000, random_state=random_state)
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=5) if probability else base
    else:
        clf = SVC(kernel=kernel, C=C, gamma=gamma, probability=probability, random_state=random_state)
    return clf


def cv_metrics(
    X: pd.DataFrame,
    y: np.ndarray,
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str | float = "scale",
    cv_folds: int = 5,
) -> Dict[str, float]:
    """
    5-fold CV
    """
    clf = make_svm(kernel=kernel, C=C, gamma=gamma)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    scores = cross_validate(
        clf, X, y, cv=cv, n_jobs=None,
        scoring={
            "accuracy": "accuracy",
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
        },
        return_train_score=False,
    )

    out = {k: float(scores[f"test_{k}"].mean()) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]}
    out.update({f"{k}_std": float(scores[f"test_{k}"].std()) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]})
    return out


def fit_and_evaluate(
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_test: pd.DataFrame, y_test: np.ndarray,
    class_names: List[str],
    kernel: str = "rbf", C: float = 1.0, gamma: str | float = "scale",
):
    """
    Trains SVM and returns the fitted model. Prints a classification report and
    plots confusion matrix.
    """
    clf = make_svm(kernel=kernel, C=C, gamma=gamma)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\nClassification report (test set):")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=3))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    plt.figure(figsize=(5.4, 4.6))
    disp.plot(values_format="d", cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.show()

    try:
        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test)
        else:
            y_score = clf.decision_function(X_test)

        plot_multiclass_roc(y_test, y_score, class_names)
    except Exception as e:
        print(f"ROC plotting skipped: {e}")

    return clf


def plot_multiclass_roc(y_test: np.ndarray, y_score: np.ndarray, class_names: List[str]) -> None:
    n_classes = len(class_names)
    y_test_b = label_binarize(y_test, classes=list(range(n_classes)))

    if y_score.ndim == 1:
        y_score = np.column_stack([1 - y_score, y_score])
    elif y_score.shape[1] != n_classes:
        n_cols = min(y_score.shape[1], n_classes)
        y_score = y_score[:, :n_cols]

    fpr, tpr, roc_auc = dict(), dict(), dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_b[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_test_b.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure(figsize=(6.2, 5.0))
    for i, name in enumerate(class_names):
        plt.plot(fpr[i], tpr[i], lw=1.4, label=f"{name} (AUC={roc_auc[i]:.3f})")
    plt.plot(fpr["micro"], tpr["micro"], lw=1.8, linestyle="--", label=f"micro-average (AUC={roc_auc['micro']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC — Test Set")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.show()

# Hyperparameter Tuning
def svm_param_dists(kernel: str = "rbf") -> dict:
    if kernel == "rbf":
        return {
            "C": loguniform(1e-2, 1e2),
            "gamma": loguniform(1e-3, 1e1),
            "class_weight": [None, "balanced"],
        }
    else:
        return {
            "C": loguniform(1e-2, 1e2),
            "class_weight": [None, "balanced"],
        }
    
def tune_svm_random(
    X, y,
    kernel: str = "rbf",
    n_iter: int = 40,
    cv_folds: int = 5,
    scoring: str = "f1_macro",
    n_jobs: int | None = None,
    random_state: int = 42,
):
    clf = SVC(kernel=kernel, probability=True, random_state=42)
    dists = svm_param_dists(kernel)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rs = RandomizedSearchCV(
        clf, dists, n_iter=n_iter, cv=cv, scoring=scoring,
        n_jobs=n_jobs, refit=True, random_state=random_state, verbose=0
    )
    rs.fit(X, y)
    return rs


def search_summary(search_obj, top: int = 10) -> pd.DataFrame:
    cvres = pd.DataFrame(search_obj.cv_results_)
    cols = ["rank_test_score", "mean_test_score", "std_test_score"] + \
           [c for c in cvres.columns if c.startswith("param_")]
    return cvres[cols].sort_values("rank_test_score").head(top)
