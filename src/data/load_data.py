import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_dataset(cfg_dataset):

    # Case 1: Custom CSV dataset
    if "path" in cfg_dataset and cfg_dataset.path:
        data = pd.read_csv(cfg_dataset.path)
        if not cfg_dataset.target:
            raise ValueError("For custom dataset, you must provide 'target' column name in config.")
        
        X = data.drop(columns=[cfg_dataset.target])
        y = data[cfg_dataset.target]

    # Case 2: Built-in sklearn dataset
    else:
        name = cfg_dataset.name.lower()
        if name == "iris":
            data = datasets.load_iris(as_frame=True)
            X, y = data.data, data.target
        elif name in ("california_housing", "cal_housing"):
            data = datasets.fetch_california_housing(as_frame=True)
            X, y = data.data, data.target
        elif name == "diabetes":
            data = datasets.load_diabetes(as_frame=True)
            X, y = data.data, data.target
        else:
            raise ValueError(f"Unknown dataset: {name}")
        
    
    # -------------------
    # Handle duplicates & missing values
    # -------------------
    before_rows = X.shape[0]
    data_cleaned = pd.concat([X, y], axis=1).drop_duplicates() #.dropna()
    after_rows = data_cleaned.shape[0]
    
    if before_rows != after_rows:
        if "path" in cfg_dataset and cfg_dataset.path:
            # custom dataset → use target from config
            X = data_cleaned.drop(columns=[cfg_dataset.target])
            y = data_cleaned[cfg_dataset.target]
        else:
            # sklearn dataset → use pandas Series name
            X = data_cleaned.drop(columns=[y.name])
            y = data_cleaned[y.name]
        print(f"Removed {before_rows - after_rows} duplicate rows.")
    else:
        print("No duplicate values found.")
        
        
    # -------------------
    # Handle Outliers if needed
    # -------------------
    if getattr(cfg_dataset, "handle_outliers", False):
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        # temporary fill NaN with median just for outlier detection
        X_temp = X.copy()
        for col in numeric_cols:
            X_temp[col] = X_temp[col].fillna(X_temp[col].median())

        mask = pd.Series(True, index=X.index)

        for col in numeric_cols:
            Q1 = X_temp[col].quantile(0.25)
            Q3 = X_temp[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            mask &= (X_temp[col] >= lower) & (X_temp[col] <= upper)

        before_outliers = X.shape[0]
        X = X[mask]
        y = y.loc[mask]
        after_outliers = X.shape[0]

        print(f"Removed {before_outliers - after_outliers} outlier rows.")
    else:
        print("Skipping outlier handling (disabled in config).")

    # -------------------  
    # Train-Test Split
    # -------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg_dataset.test_size,
        random_state=cfg_dataset.random_state,
        #stratify=y if cfg_dataset.type == "classification" else None
    )
    
    

    #Handle target encoding for classification
    if cfg_dataset.type == "classification" and y_train.dtype == "object":
        # If target is object or categorical, apply LabelEncoder
        if y_train.dtype == "object" or str(y_train.dtype).startswith("category"):
            le = LabelEncoder()
            y_train = le.fit_transform(y_train)
            y_test = le.transform(y_test)  # use same encoder!
        else:
            y_train=np.array(y_train)
            y_test=np.array(y_test)
    elif cfg_dataset.type == "regression":
        # Keep as is (numeric)
        y_train = np.array(y_train, dtype=float)
        y_test = np.array(y_test, dtype=float)

    print(f"values in y_train: {np.unique(y_train)}")
    # Return data + type (classification/regression)
    return X_train, X_test, y_train, y_test, cfg_dataset.type
