"""Train and export the evaluated RCEL 506 lung nonutilization pipeline."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["age", "bmi", "referral_year"]
CATEGORICAL_FEATURES = [
    "gender",
    "race",
    "abo_blood_type",
    "brain_death",
    "cause_of_death_unos",
    "mechanism_of_death",
    "circumstances_of_death",
    "opo",
    "referral_day_of_week",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_cohort(data_path: Path):
    df = pd.read_csv(data_path, low_memory=False)

    required_columns = {
        "outcome_lung_left",
        "outcome_lung_right",
        "height_in",
        "weight_kg",
        *(set(MODEL_FEATURES) - {"bmi"}),
    }
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    has_lung_outcome = (
        df["outcome_lung_left"].notna()
        | df["outcome_lung_right"].notna()
    )
    cohort = df.loc[has_lung_outcome].copy()

    any_lung_transplanted = (
        cohort["outcome_lung_left"].eq("Transplanted")
        | cohort["outcome_lung_right"].eq("Transplanted")
    )
    cohort["lung_nonutilized"] = (~any_lung_transplanted).astype(int)

    cohort.loc[cohort["height_in"] <= 0, "height_in"] = np.nan
    cohort.loc[cohort["weight_kg"] <= 0, "weight_kg"] = np.nan
    height_m = cohort["height_in"] * 0.0254
    cohort["bmi"] = cohort["weight_kg"] / height_m.pow(2)

    return df, cohort


def build_pipeline():
    numeric_process = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_process = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_process, NUMERIC_FEATURES),
            ("categorical", categorical_process, CATEGORICAL_FEATURES),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        [("preprocessor", preprocessor), ("model", classifier)]
    )


def metric_dictionary(actual, predictions, probabilities):
    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(
            precision_score(actual, predictions, zero_division=0)
        ),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "average_precision": float(
            average_precision_score(actual, probabilities)
        ),
    }


def bootstrap_f1_gain(actual, baseline_predictions, optimized_predictions):
    rng = np.random.default_rng(42)
    actual = np.asarray(actual)
    baseline_predictions = np.asarray(baseline_predictions)
    optimized_predictions = np.asarray(optimized_predictions)
    differences = []

    for _ in range(2000):
        indices = rng.choice(len(actual), size=len(actual), replace=True)
        sampled_actual = actual[indices]
        if len(np.unique(sampled_actual)) < 2:
            continue
        baseline_f1 = f1_score(
            sampled_actual,
            baseline_predictions[indices],
            zero_division=0,
        )
        optimized_f1 = f1_score(
            sampled_actual,
            optimized_predictions[indices],
            zero_division=0,
        )
        differences.append(optimized_f1 - baseline_f1)

    lower, upper = np.percentile(differences, [2.5, 97.5])
    observed = f1_score(actual, optimized_predictions, zero_division=0) - f1_score(
        actual, baseline_predictions, zero_division=0
    )
    return {
        "observed_f1_gain": float(observed),
        "lower_95": float(lower),
        "upper_95": float(upper),
        "resamples": 2000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to the authorized OPOReferrals.csv file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/lung_nonutilization_bundle.joblib"),
        help="Output path for the deployable model bundle.",
    )
    args = parser.parse_args()

    original, cohort = prepare_cohort(args.data)
    X = cohort[MODEL_FEATURES].copy()
    y = cohort["lung_nonutilized"].copy()

    if set(y.unique()) != {0, 1}:
        raise ValueError("The target must contain both binary classes 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = build_pipeline()
    model.fit(X_train, y_train)
    optimized_predictions = model.predict(X_test)
    optimized_probabilities = model.predict_proba(X_test)[:, 1]

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_probabilities = baseline.predict_proba(X_test)[:, 1]

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
    )
    importance_table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "mean_importance": importance.importances_mean,
            "std_importance": importance.importances_std,
        }
    ).sort_values("mean_importance", ascending=False)

    categories = {}
    category_defaults = {}
    for feature in CATEGORICAL_FEATURES:
        if feature == "brain_death":
            categories[feature] = [False, True]
            category_defaults[feature] = bool(X_train[feature].mode().iloc[0])
        else:
            categories[feature] = sorted(
                X_train[feature].dropna().astype(str).unique().tolist()
            )
            category_defaults[feature] = str(X_train[feature].mode().iloc[0])

    optimized_metrics = metric_dictionary(
        y_test, optimized_predictions, optimized_probabilities
    )
    baseline_metrics = metric_dictionary(
        y_test, baseline_predictions, baseline_probabilities
    )

    bundle = {
        "model": model,
        "model_features": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": categories,
        "category_defaults": category_defaults,
        "numeric_defaults": {
            feature: float(X_train[feature].median())
            for feature in NUMERIC_FEATURES
        },
        "ui_defaults": {
            "height_in": float(cohort["height_in"].median()),
            "weight_kg": float(cohort["weight_kg"].median()),
        },
        "referral_years": sorted(
            cohort["referral_year"].dropna().astype(int).unique().tolist()
        ),
        "metrics": optimized_metrics,
        "baseline_metrics": baseline_metrics,
        "confusion_matrix": confusion_matrix(
            y_test, optimized_predictions, labels=[0, 1]
        ).tolist(),
        "bootstrap": bootstrap_f1_gain(
            y_test, baseline_predictions, optimized_predictions
        ),
        "feature_importance": importance_table.to_dict(orient="records"),
        "cohort": {
            "original_referrals": int(len(original)),
            "lung_outcome_donors": int(len(cohort)),
            "at_least_one_transplanted": int((y == 0).sum()),
            "no_lung_transplanted": int((y == 1).sum()),
        },
        "split": {
            "training_donors": int(len(X_train)),
            "testing_donors": int(len(X_test)),
            "test_fraction": 0.20,
            "random_state": 42,
        },
        "model_configuration": {
            "algorithm": "RandomForestClassifier",
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "optimization_metric": "F1",
            "positive_class": "No lung transplanted",
        },
        "created_date": date.today().isoformat(),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)

    print(f"Saved model bundle to: {args.output}")
    print(f"Cohort donors: {len(cohort):,}")
    print(f"Training donors: {len(X_train):,}")
    print(f"Testing donors: {len(X_test):,}")
    print(f"Test F1: {optimized_metrics['f1']:.3f}")
    print(f"Test ROC-AUC: {optimized_metrics['roc_auc']:.3f}")
    print("Confusion matrix:")
    print(np.asarray(bundle["confusion_matrix"]))


if __name__ == "__main__":
    main()

