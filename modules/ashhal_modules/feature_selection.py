import os
from typing import Tuple, List

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import RFE, RFECV
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold

import matplotlib.pyplot as plt


EXCLUDE_COLS = ["price", "service fee", "last review", "price_bin"]

def load_and_prepare(
    dataset_rel_path: str = "../../dataset/df_scaled.csv",
    q = (0.0, 0.33, 0.66, 1.0),
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """
    Loads the scaled dataset, creates a 3-class target 'price_bin' via quantiles,
    and returns the feature matrix X, label vector y, and feature names.
    """
    this_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.normpath(os.path.join(this_dir, dataset_rel_path))
    df = pd.read_csv(path)

    df = df[df["price"].notna()].copy()
    df["price_bin"] = pd.qcut(df["price"], q=q, labels=["Low", "Med", "High"], duplicates="drop")

    X = df.drop(columns=[c for c in EXCLUDE_COLS if c in df.columns])
    feat_names = list(X.columns)

    le = LabelEncoder()
    y = le.fit_transform(df["price_bin"].values)

    print(f"RFE dataset: X={X.shape}, y={y.shape} (classes={list(le.classes_)})")
    return X, y, feat_names

def linear_svc(C: float = 1.0, random_state: int = 42) -> LinearSVC:
    return LinearSVC(
        C=C,
        penalty="l2",
        loss="squared_hinge",
        dual="auto",
        max_iter=5000,
        random_state=random_state,
    )

def run_rfe(
    X: pd.DataFrame,
    y: np.ndarray,
    n_features_to_select: int = 15,
    step: int | float = 1,
    C: float = 1.0,
    random_state: int = 42,
):
    """
    Performs RFE using a linear SVM base estimator (LinearSVC).
    """
    base = linear_svc(C=C, random_state=random_state)

    rfe = RFE(
        estimator=base,
        n_features_to_select=n_features_to_select,
        step=step,
        importance_getter="auto",
    )
    rfe.fit(X, y)

    support = rfe.support_
    selected_names = list(X.columns[support])

    coef_full = np.zeros(len(X.columns))
    try:
        coef_abs = np.mean(np.abs(rfe.estimator_.coef_), axis=0)
        coef_full[support] = coef_abs
    except Exception:
        pass

    ranking_df = pd.DataFrame({
        "feature": X.columns,
        "selected": support,
        "rank": rfe.ranking_,
        "coef_abs": coef_full,  
    }).sort_values(["selected", "coef_abs", "rank"], ascending=[False, False, True])

    print(f"RFE selected {support.sum()} features.")
    return support, selected_names, ranking_df, rfe


def run_rfecv(
    X: pd.DataFrame,
    y: np.ndarray,
    step: int | float = 1,
    C: float = 1.0,
    scoring: str = "f1_macro",
    cv_folds: int = 5,
    min_features_to_select: int = 8,
    random_state: int = 42,
):
    """
    RFECV: chooses the best number of features via cross-validated score.
    """
    base = linear_svc(C=C, random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rfecv = RFECV(
        estimator=base,
        step=step,
        cv=cv,
        scoring=scoring,
        min_features_to_select=min_features_to_select,
    )
    rfecv.fit(X, y)

    best_k = int(rfecv.n_features_)
    support = rfecv.support_
    selected_names = list(X.columns[support])

    print(f"RFECV selected k={best_k} features (scoring={scoring}, cv={cv_folds}-fold).")
    return support, selected_names, best_k, rfecv


def plot_rfecv_curve(rfecv) -> None:
    """
    Plots CV score vs number of features kept.
    """
    ks, scores = None, None

    cvres = rfecv.cv_results_
    scores = cvres.get("mean_test_score", None)
    ks = cvres.get("n_features", None)

    if ks is None and scores is not None:
        min_k = getattr(rfecv, "min_features_to_select", 1)
        ks = np.arange(min_k, min_k + len(scores))

    plt.figure(figsize=(6, 4))
    plt.plot(ks, scores, marker="o")
    plt.xlabel("Number of features kept")
    plt.ylabel("CV score")
    plt.title("RFECV: score vs number of features")
    plt.tight_layout()
    plt.show()



def selected_subset(X: pd.DataFrame, support_mask: np.ndarray) -> pd.DataFrame:
    return X.loc[:, X.columns[support_mask]].copy()

def plot_selected_importance(ranking_df: pd.DataFrame, top_n: int = 15):
    """
    Bar chart of the top selected features by absolute coefficient magnitude.
    """
    df_plot = ranking_df[ranking_df["selected"]].copy()
    df_plot = df_plot.sort_values("coef_abs", ascending=False).head(top_n)

    plt.figure(figsize=(8, 5))
    plt.barh(df_plot["feature"], df_plot["coef_abs"])
    plt.gca().invert_yaxis()
    plt.xlabel("|coef| (LinearSVC in RFE)")
    plt.title(f"Top {len(df_plot)} selected features by importance")
    plt.tight_layout()
    plt.show()
