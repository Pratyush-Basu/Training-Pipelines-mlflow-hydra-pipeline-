from typing import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import pandas as pd
from collections import Counter
from imblearn.over_sampling import SMOTE



def preprocess_data(X_train, X_test, y_train, task_type, imbalance_threshold=0.7):
    """
    Preprocess data: scale numeric features, encode categorical features.
    Works for both classification & regression problems.
    """

    # Detect numeric & categorical columns
    numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X_train.select_dtypes(include=["object", "category"]).columns
    
    
    # Detect binary numeric columns and move them
    binary_numeric = [col for col in numeric_features if X_train[col].nunique() <= 2]
    
    numeric_features = numeric_features.drop(binary_numeric)
    categorical_features = categorical_features.union(binary_numeric)
    
    print(f"Numeric features: {list(numeric_features)}")
    print(f"Categorical features: {list(categorical_features)}")

    # Define transformers
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")), # fill NaNs with median
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")), # fill NaNs with mode
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine into column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Fit on training data, transform both train and test
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    print("X_train_processed shape:", X_train_processed.shape)
    print("X_test_processed shape:", X_test_processed.shape)
    
    print("-------------------------------\ny_train shape:", y_train.shape)
    
    
    # --------------------------
    # Handle imbalance (for classification only)
    # --------------------------
    if task_type == "classification":
        counter = Counter(y_train)
        majority = max(counter.values())
        minority = min(counter.values())
        ratio = minority / majority  # imbalance ratio

        print(f"Class distribution in y_train: {counter}, ratio: {ratio:.2f}")

        if task_type == "classification" and ratio < imbalance_threshold:
            sm = SMOTE(random_state=42)
            X_train_processed, y_train = sm.fit_resample(X_train_processed, y_train)
            print(f"Applied SMOTE: new training size = {X_train_processed.shape[0]}")
        else:
            print("Classes roughly balanced, no resampling applied.")
            
    else:
        print("Regression task, skipping imbalance handling.")

    
    return X_train_processed, X_test_processed, y_train, preprocessor

    
