import os
from typing import Tuple, List

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import RFE
from sklearn.svm import LinearSVC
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


def run_rfe(
    X: pd.DataFrame,
    y: np.ndarray,
    n_features_to_select: int = 15,
    step: int | float = 1,
    random_state: int = 42,
):
    """
    Performs RFE using a linear SVM base estimator (LinearSVC).
    """
    base = LinearSVC(
        penalty="l2",
        loss="squared_hinge",
        dual="auto",
        max_iter=5000,
        random_state=random_state,
    )

    rfe = RFE(
        estimator=base,
        n_features_to_select=n_features_to_select,
        step=step,
        importance_getter="auto",
    )
    rfe.fit(X, y)

    support = rfe.support_
    selected_names = list(X.columns[support])

    coef_abs = None
    try:
        coef_abs = np.mean(np.abs(rfe.estimator_.coef_), axis=0)
        coef_full = np.zeros(len(X.columns))
        coef_full[support] = coef_abs
    except Exception:
        coef_full = np.zeros(len(X.columns))

    ranking_df = pd.DataFrame({
        "feature": X.columns,
        "selected": support,
        "rank": rfe.ranking_,
        "coef_abs": coef_full,
    }).sort_values(["selected", "coef_abs", "rank"], ascending=[False, False, True])

    print(f"RFE selected {support.sum()} features.")
    return support, selected_names, ranking_df, rfe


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
