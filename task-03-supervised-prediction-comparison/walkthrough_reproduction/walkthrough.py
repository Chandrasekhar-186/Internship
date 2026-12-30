"""Walkthrough Reproduction — Supervised Prediction Basics (scikit-learn).

Reproduces a standard supervised regression & classification walkthrough using
built-in scikit-learn teaching datasets:
  - Regression: ``load_diabetes`` (Dummy vs Linear baseline on a dev split)
  - Classification: ``load_iris`` (LogisticRegression vs KNN inside scaled pipelines)

Note: The original Sheet 3 walkthrough file was not present in the workspace,
so this script transparently reproduces a canonical scikit-learn pipeline
walkthrough with built-in datasets only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes, load_iris
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    out_dir = Path(__file__).resolve().parent

    # 1. Regression walkthrough on built-in diabetes dataset (1 feature: BMI)
    diab = load_diabetes(as_frame=True)
    X_reg = diab.data[["bmi"]].to_numpy()
    y_reg = diab.target.to_numpy()
    Xr_dev, Xr_test, yr_dev, yr_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    dummy_reg = DummyRegressor(strategy="mean")
    lin_reg = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])

    dummy_cv_rmse = -cross_val_score(
        dummy_reg, Xr_dev, yr_dev, cv=5, scoring="neg_root_mean_squared_error"
    )
    lin_cv_rmse = -cross_val_score(
        lin_reg, Xr_dev, yr_dev, cv=5, scoring="neg_root_mean_squared_error"
    )
    lin_reg.fit(Xr_dev, yr_dev)
    lin_test_rmse = float(np.sqrt(np.mean((lin_reg.predict(Xr_test) - yr_test) ** 2)))

    # 2. Classification walkthrough on built-in iris dataset
    iris = load_iris()
    Xc_dev, Xc_test, yc_dev, yc_test = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    clf_logreg = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))]
    )
    clf_knn = Pipeline(
        [("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]
    )

    lr_acc = cross_val_score(clf_logreg, Xc_dev, yc_dev, cv=cv, scoring="accuracy")
    knn_acc = cross_val_score(clf_knn, Xc_dev, yc_dev, cv=cv, scoring="accuracy")
    clf_logreg.fit(Xc_dev, yc_dev)
    test_acc = float(clf_logreg.score(Xc_test, yc_test))

    lines = [
        "=" * 68,
        "WALKTHROUGH REPRODUCTION (BUILT-IN SCIKIT-LEARN DATASETS)",
        "=" * 68,
        "1. Regression — load_diabetes (single feature: bmi, n=442)",
        f"   Dev / Test split : {len(Xr_dev)} / {len(Xr_test)}",
        f"   DummyRegressor 5-fold CV RMSE : {dummy_cv_rmse.mean():.2f} +/- {dummy_cv_rmse.std():.2f}",
        f"   LinearRegression 5-fold CV RMSE: {lin_cv_rmse.mean():.2f} +/- {lin_cv_rmse.std():.2f}",
        f"   Selected LinearRegression held-out test RMSE: {lin_test_rmse:.2f}",
        "",
        "2. Classification — load_iris (4 features, 3 classes, n=150)",
        f"   Dev / Test split : {len(Xc_dev)} / {len(Xc_test)} (stratified)",
        f"   LogisticRegression (scaled pipeline) 5-fold CV Acc: {lr_acc.mean():.4f} +/- {lr_acc.std():.4f}",
        f"   KNN (k=5, scaled pipeline) 5-fold CV Acc          : {knn_acc.mean():.4f} +/- {knn_acc.std():.4f}",
        f"   Selected LogisticRegression held-out test Acc     : {test_acc:.4f}",
        "=" * 68,
    ]
    text = "\n".join(lines)
    (out_dir / "walkthrough_output.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
