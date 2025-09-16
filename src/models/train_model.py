from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)


def get_model_instance(model_name, task_type, params):
    """
    Return an untrained model instance based on model_name and task_type.

    Parameters:
    - model_name: str, "logistic_regression", "random_forest", "gradient_boosting"
    - task_type: str, "classification" or "regression"
    - params: dict, hyperparameters for the model

    Returns:
    - sklearn model instance (unfitted)
    """
    model_name = model_name.lower()

    if model_name == "logistic_regression":
        if task_type != "classification":
            raise ValueError("Logistic Regression is only for classification tasks.")
        return LogisticRegression(**params)

    elif model_name == "random_forest":
        return (
            RandomForestClassifier(**params) if task_type == "classification"
            else RandomForestRegressor(**params)
        )

    elif model_name == "gradient_boosting":
        return (
            GradientBoostingClassifier(**params) if task_type == "classification"
            else GradientBoostingRegressor(**params)
        )
        

    else:
        raise ValueError(f"Unknown model name: {model_name}")


def train_model(cfg_model, X_train_proc, y_train, task_type):
    """
    Train a model based on config and task type (classification/regression).

    This is for normal training without GridSearchCV.
    """
    model = get_model_instance(cfg_model.name, task_type, cfg_model.params)
    model.fit(X_train_proc, y_train)
    return model
