"""
Step 4: Evaluate the saved local model and inspect top risk factors.
"""

from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from preprocessing import load_clean_data, split_data


def run_evaluation():
    """Load saved dropout_model.joblib and print Test Set evaluation report."""
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "processed" / "punjab_child_vaccination.csv"
    model_path = project_root / "models" / "dropout_model.joblib"

    _, X, y = load_clean_data(csv_path)
    _, _, X_test, _, _, y_test = split_data(X, y)

    pipeline = joblib.load(model_path)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("=== TEST SET CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, target_names=["Completed (0)", "Dropout (1)"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    # Show top feature weights/importances from the trained model
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = pre.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        scores = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        scores = abs(clf.coef_[0])
    else:
        return

    top_idx = scores.argsort()[::-1][:10]
    print("\nTop 10 Most Influential Risk Factors:")
    for idx in top_idx:
        print(f"  {feature_names[idx]}: {scores[idx]:.4f}")


if __name__ == "__main__":
    run_evaluation()
