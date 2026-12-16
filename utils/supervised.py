"""Model Supervised Learning (Regresi)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

MODEL_NAMES = {"random_forest": "Random Forest", "adaboost": "AdaBoost"}


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Pengaman bila data belum dibersihkan di halaman Upload.

    Numerik: isi missing dengan median. Kategorik: isi dengan modus + one-hot.
    Model berbasis pohon tidak memerlukan scaling. Karena berada di dalam Pipeline,
    preprocessing ini hanya di-fit pada data training (tidak terjadi data leakage).
    """
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ], verbose_feature_names_out=False)


def _build_model(key: str, params: dict, random_state: int):
    if key == "random_forest":
        return RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    # AdaBoost dengan Decision Tree sebagai weak learner
    p = dict(params)
    depth = p.pop("max_depth", 3)
    return AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=depth, random_state=random_state),
        random_state=random_state, **p,
    )


def run_supervised_learning(df: pd.DataFrame, target: str, features: list[str],
                            test_size: float = 0.2, random_state: int = 42,
                            rf_params: dict | None = None, ada_params: dict | None = None,
                            models: list[str] | None = None) -> dict:
    """Melatih model terpilih dan mengembalikan hasil evaluasi.

    Struktur hasil:
        comparison  : DataFrame, baris = MAE/RMSE/R2, kolom = nama model
        best_model  : nama model dengan RMSE terkecil
        train_size, test_size : jumlah data training/testing
        <key model> : {"name", "params", "metrics", "predictions"(Actual, Predicted),
                       "feature_importance"(Feature, Importance)}
    """
    models = models or ["random_forest", "adaboost"]
    params = {"random_forest": rf_params or {}, "adaboost": ada_params or {}}

    data = df[features + [target]].dropna(subset=[target])
    X, y = data[features], data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )

    results = {"train_size": len(X_train), "test_size": len(X_test),
               "target": target, "features": features, "models": models}
    comparison = {}

    for key in models:
        pipe = Pipeline([
            ("prep", _preprocessor(X_train)),
            ("model", _build_model(key, params[key], random_state)),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": r2_score(y_test, y_pred),
        }
        comparison[MODEL_NAMES[key]] = metrics

        importance = (
            pd.DataFrame({
                "Feature": pipe.named_steps["prep"].get_feature_names_out(),
                "Importance": pipe.named_steps["model"].feature_importances_,
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

        results[key] = {
            "name": MODEL_NAMES[key],
            "params": params[key],
            "metrics": metrics,
            "predictions": pd.DataFrame(
                {"Actual": y_test.values, "Predicted": y_pred}, index=y_test.index),
            "feature_importance": importance,
        }

    results["comparison"] = pd.DataFrame(comparison)
    results["best_model"] = results["comparison"].loc["RMSE"].idxmin()
    return results
