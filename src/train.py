"""
Step 3: Train 3 Scikit-Learn models from scratch (no pretrained models)
and select the best model based on Validation ROC-AUC and Recall.

Models compared:
1. Logistic Regression (Baseline)
2. Decision Tree Classifier
3. Random Forest Classifier
"""

import json
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocessing import build_preprocessor, load_clean_data, split_data


def evaluate_predictions(y_true, y_pred, y_prob):
    """Compute standard classification metrics for healthcare dropout prediction."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def train_and_select_models():
    """Train all 3 models on Train split, compare on Validation, and test the winner."""
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "processed" / "punjab_child_vaccination.csv"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    _, X, y = load_clean_data(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # Three syllabus-aligned Scikit-Learn classifiers (no pretrained weights)
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=10,
            class_weight="balanced", random_state=42
        ),
    }

    trained_pipelines = {}
    val_results = {}

    print("=== VALIDATION SET COMPARISON ===")
    for name, clf in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = evaluate_predictions(y_val, val_pred, val_prob)

        trained_pipelines[name] = pipe
        val_results[name] = metrics
        print(f"{name:20s} -> {metrics}")

    # Select best model using Validation ROC-AUC (with Recall as tie-breaker)
    best_name = max(
        val_results.keys(),
        key=lambda m: (val_results[m]["roc_auc"], val_results[m]["recall"]),
    )
    best_pipeline = trained_pipelines[best_name]

    # Final unbiased evaluation on Test split
    test_pred = best_pipeline.predict(X_test)
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_pred, test_prob)
    cm = confusion_matrix(y_test, test_pred).tolist()

    # Save trained pipeline locally (used by local Flask web app)
    model_path = models_dir / "dropout_model.joblib"
    joblib.dump(best_pipeline, model_path)

    summary = {
        "best_model": best_name,
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "validation_comparison": val_results,
        "test_metrics": test_metrics,
        "confusion_matrix": cm,
    }
    with open(models_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSelected Best Model: {best_name}")
    print(f"Test Set Metrics:    {test_metrics}")
    print(f"Confusion Matrix:    {cm}")
    print(f"Saved model to:      {model_path}")


if __name__ == "__main__":
    train_and_select_models()
