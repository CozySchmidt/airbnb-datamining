import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Classification Libraries
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import feature_selection_trevor as fs

def load_and_split_data():
    """
    Loads dataset, samples it, and separates features (X) by target (y) (price_bin)
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_script_dir, '../../dataset/df_scaled.csv')
    clean_path = os.path.normpath(dataset_path)
    df = pd.read_csv(clean_path)

    df['price_bin'] = pd.qcut(df['price'], q=[0, .33, .66, 1], labels=['Low', 'Med', 'High'])

    if 'last review' in df.columns:
        df['last review'] = pd.to_datetime(df['last review'], errors='coerce')
        max_date = df['last review'].max()
        df['days_since_review'] = (max_date - df['last review']).dt.days
        df['days_since_review'] = df['days_since_review'].fillna(df['days_since_review'].median())

    df_sample = df.sample(5000, random_state=42)


    drop_cols = ['price', 'service fee', 'last review', 'price_bin']
    
    X = df_sample.drop(columns=drop_cols)
    y = df_sample['price_bin']

    print(f"Features: {X.shape}, Target: {y.shape}")

    return X, y, df_sample

def perform_split(X, y, test_size=0.2):
    """
    Helper function to split data
    """
    return train_test_split(X, y, test_size=test_size, random_state=42)


def train_and_evaluate_knn(X, y, k=5):
    """
    Splits data, trains KNN, and prints metrics.
    """
    X_train, X_test, y_train, y_test = perform_split(X, y)

    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"KNN Classification Results")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    return knn, X_test, y_test, y_pred


def tune_and_evaluate_knn(X, y):
    """
    Splits data, runs GridSearchCV to find best hyperparameters,
    and evaluates the best model on the test set.
    """
    X_train, X_test, y_train, y_test = perform_split(X, y)

    param_grid = {
        'n_neighbors': list(range(1, 31)),
        'weights': ['uniform', 'distance']
    }

    grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)

    print(f"Optimal k value found: {grid.best_params_['n_neighbors']}")
    print(f"Best cross-validation score: {grid.best_score_:.3f}")

    best_knn = grid.best_estimator_
    y_pred = best_knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"KNN Classification Results (GridSearch)")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return best_knn, X_test, y_test, y_pred

def plot_confusion_matrix(y_test, y_pred, title="KNN Confusion Matrix"):
    """
    Plots a heatmap of the confusion matrix.
    """
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

def get_selected_features(df_sample):
    """
    Uses the logic from feature_selection_trevor.py to get the best features.
    """
    mi_df = fs.compute_mutual_information(df_sample)
    
    fs.plot_feature_importance(mi_df, 10)
    
    top_features = fs.get_top_features_list(mi_df, 10)
    return top_features