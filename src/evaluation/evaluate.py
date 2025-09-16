from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
import numpy as np


def evaluate_model(model, X_test, y_test, task_type):
    """
    Evaluate model based on task type and return metrics + plots.
    """
    y_pred = model.predict(X_test)

    metrics = {}
    plots = {}

    if task_type == "classification":
        # Core metrics
        metrics["accuracy"] = accuracy_score(y_test, y_pred)
        metrics["f1"] = f1_score(y_test, y_pred, average="weighted")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plots["confusion_matrix"] = cm

        # ROC Curve + AUC (only if binary classification)
        if len(np.unique(y_test)) == 2:
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            metrics["auc"] = auc
            plots["roc_curve"] = (fpr, tpr)

    elif task_type == "regression":
        metrics["rmse"] = np.sqrt(mean_squared_error(y_test, y_pred))
        metrics["r2"] = r2_score(y_test, y_pred)

    else:
        raise ValueError(f"Unknown task type: {task_type}")

    return metrics, plots
