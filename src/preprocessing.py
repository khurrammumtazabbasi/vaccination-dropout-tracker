"""
Step 2: Data preprocessing and train/validation/test splitting.

Uses scikit-learn ColumnTransformer and Pipeline so imputation, scaling,
and one-hot encoding are fit ONLY on the training set (preventing data leakage).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["child_age_months", "bcg_received"]
CATEGORICAL_FEATURES = [
    "district",
    "division",
    "residence",
    "child_gender",
    "mother_education",
    "wealth_quintile",
    "has_vaccination_card",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "dropout"


def load_clean_data(csv_path):
    """Load the cleaned Punjab child vaccination CSV into X and y."""
    df = pd.read_csv(csv_path)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int)
    return df, X, y


def split_data(X, y, random_state=42):
    """
    Split dataset into 70% Train, 15% Validation, and 15% Test sets.

    Uses stratified splitting so the dropout percentage stays balanced
    across all three splits.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    """Create a ColumnTransformer for numeric and categorical survey columns."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor
