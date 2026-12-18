"""Business logic for the AquaSentinel AI Streamlit dashboard.

This module operates only on data explicitly supplied by the user.
It does not load, generate, or claim to contain scientific observations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a defensive copy after checking that the input is usable."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("The input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The uploaded dataset is empty.")
    if frame.columns.duplicated().any():
        raise ValueError("The dataset contains duplicate column names.")
    return frame.copy()


def _validate_features(
    frame: pd.DataFrame, feature_columns: List[str]
) -> List[str]:
    if not feature_columns:
        raise ValueError("Select at least one feature column.")
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Feature columns not found: {missing}")

    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(
            "All selected features must be numeric. "
            f"Non-numeric columns: {non_numeric}"
        )

    usable = [
        column for column in feature_columns
        if frame[column].notna().any()
    ]
    if not usable:
        raise ValueError("Selected features contain no usable numeric values.")
    return usable


def train_random_forest(
    frame: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    test_size: float = 0.2,
    n_estimators: int = 300,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train and evaluate a Random Forest using an uploaded labelled CSV.

    Returns a dictionary containing the fitted pipeline, real hold-out metrics,
    predictions, confusion matrix, report, and feature importances.
    """
    data = _validate_frame(frame)

    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")
    if target_column in feature_columns:
        raise ValueError("The target column cannot also be a feature.")
    if not 0.1 <= float(test_size) <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5.")
    if int(n_estimators) < 10:
        raise ValueError("n_estimators must be at least 10.")

    features = _validate_features(data, list(feature_columns))
    usable = data[features + [target_column]].dropna(subset=[target_column])

    if usable[target_column].nunique() < 2:
        raise ValueError("The target must contain at least two distinct classes.")

    X = usable[features]
    y_original = usable[target_column].astype(str)
    class_counts = y_original.value_counts()
    stratify = y_original if class_counts.min() >= 2 else None

    if len(usable) < 5:
        raise ValueError("At least five labelled rows are required.")

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_original,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=stratify,
        )
    except ValueError as exc:
        raise ValueError(
            "The dataset is too small for the selected train/test split. "
            "Add more labelled examples or adjust the test size."
        ) from exc

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=int(n_estimators),
                    random_state=int(random_state),
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    labels = sorted(y_original.unique().tolist())
    cm = confusion_matrix(y_test, predictions, labels=labels)
    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    classifier = model.named_steps["classifier"]
    importances = pd.DataFrame(
        {
            "feature": features,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
    }

    predictions_frame = pd.DataFrame(
        {
            "row_index": X_test.index,
            "actual": y_test.to_numpy(),
            "predicted": predictions,
        }
    )

    return {
        "model": model,
        "metrics": metrics,
        "confusion_matrix": cm,
        "class_labels": labels,
        "classification_report": report,
        "feature_importances": importances,
        "predictions": predictions_frame,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": features,
        "target_column": target_column,
        "warning": (
            "Metrics are calculated only on the uploaded dataset's hold-out split. "
            "They are not evidence of field or operational performance."
        ),
    }


def detect_spectral_anomalies(
    frame: pd.DataFrame,
    feature_columns: List[str],
    contamination: float = 0.05,
    n_estimators: int = 250,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit Isolation Forest to uploaded numeric spectral features.

    The output flags statistical outliers only. It does not identify algae,
    cyanobacteria, toxins, or a confirmed ecological event.
    """
    data = _validate_frame(frame)

    if not 0.001 <= float(contamination) <= 0.5:
        raise ValueError("contamination must be between 0.001 and 0.5.")
    if int(n_estimators) < 10:
        raise ValueError("n_estimators must be at least 10.")

    features = _validate_features(data, list(feature_columns))
    X = data[features]

    if len(data) < 5:
        raise ValueError("At least five rows are required for anomaly detection.")

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    model = IsolationForest(
        n_estimators=int(n_estimators),
        contamination=float(contamination),
        random_state=int(random_state),
        n_jobs=-1,
    )
    labels = model.fit_predict(X_imputed)
    scores = model.decision_function(X_imputed)

    # Isolation Forest returns -1 for anomalies and 1 for inliers.
    results = data.copy()
    results["anomaly"] = labels == -1
    results["anomaly_label"] = np.where(labels == -1, "Anomaly", "Normal")
    results["anomaly_score"] = scores

    summary = {
        "n_samples": int(len(results)),
        "n_anomalies": int(np.sum(labels == -1)),
        "anomaly_rate": float(np.mean(labels == -1)),
        "contamination_parameter": float(contamination),
        "features": features,
    }

    return {
        "model": model,
        "imputer": imputer,
        "results": results,
        "summary": summary,
        "warning": (
            "Anomaly flags indicate unusual patterns in the selected numeric "
            "features. They do not confirm an algal bloom, cyanobacteria, toxins, "
            "or any biological cause. Field validation is required."
        ),
    }
