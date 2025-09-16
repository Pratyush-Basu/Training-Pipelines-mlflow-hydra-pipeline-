"""""
import hydra
from omegaconf import DictConfig, OmegaConf
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, roc_curve, auc

from data.load_data import load_dataset
from preprocessing.preprocess import preprocess_data
from models.train_model import get_model_instance, train_model
from evaluation.evaluate import evaluate_model

@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    # -------------------------
    # 0. Print config
    # -------------------------
    print("Running with config:")
    print(OmegaConf.to_yaml(cfg))

    # -------------------------
    # 1. Start MLflow
    # -------------------------
    mlflow.set_experiment("training_pipeline")
    with mlflow.start_run():
        # -------------------------
        # 2. Load dataset
        # -------------------------
        X_train, X_test, y_train, y_test, task_type = load_dataset(cfg.dataset)

        # -------------------------
        # 3. Preprocess
        # -------------------------
        X_train_proc, X_test_proc, preprocessor = preprocess_data(X_train, X_test)

        # -------------------------
        # 4. Create base model
        # -------------------------
        base_model = get_model_instance(cfg.model.name, task_type, cfg.model.params)

        # -------------------------
        # 5. Hyperparameter search (GridSearchCV)
        # -------------------------
        if "search" in cfg.train and cfg.train.search.enabled:
            model_name = cfg.model.name.lower()
            param_grid = cfg.train.search.param_grid.get(model_name, {})
            search = GridSearchCV(
                base_model,
                param_grid=param_grid,
                cv=cfg.train.search.cv,
                scoring=cfg.train.search.scoring,
                n_jobs=-1,
                verbose=2
            )
            search.fit(X_train_proc, y_train)
            model = search.best_estimator_
            mlflow.log_params(search.best_params_)
        else:
            # Normal training
            model = train_model(cfg.model, X_train_proc, y_train, task_type)
            mlflow.log_params(cfg.model.params)

        # -------------------------
        # 6. Evaluate model
        # -------------------------
        metrics, plots = evaluate_model(model, X_test_proc, y_test, task_type)
        mlflow.log_metrics(metrics)

        # -------------------------
        # 7. Log confusion matrix and ROC curve (for classification)
        # -------------------------
        if task_type == "classification":
            # Confusion matrix plot
            if "confusion_matrix" in plots:
                cm = plots["confusion_matrix"]
                plt.figure(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
                plt.xlabel("Predicted")
                plt.ylabel("Actual")
                mlflow.log_figure(plt.gcf(), "confusion_matrix.png")
                plt.close()

            # ROC curve
            if "roc_curve" in plots:
                fpr, tpr = plots["roc_curve"]
                roc_auc = metrics.get("auc", None)
                plt.figure()
                plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}" if roc_auc else "")
                plt.plot([0, 1], [0, 1], "k--")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend()
                mlflow.log_figure(plt.gcf(), "roc_curve.png")
                plt.close()

        # -------------------------
        # 8. Log model
        # -------------------------
        mlflow.sklearn.log_model(model, "model")
        print("✅ Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
    
    
import hydra
from omegaconf import DictConfig, OmegaConf
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from datetime import datetime

from data.load_data import load_dataset
from preprocessing.preprocess import preprocess_data
from models.train_model import get_model_instance, train_model
from evaluation.evaluate import evaluate_model


@hydra.main(config_path="../configs", config_name="reg", version_base=None)
def main(cfg: DictConfig):
    # -------------------------
    # 0. Print config
    # -------------------------
    print("Running with config:")
    print(OmegaConf.to_yaml(cfg))

    # -------------------------
    # 1. Start MLflow
    # -------------------------
    mlflow.set_experiment("training_pipeline")

    # Dynamic run name
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{cfg.model.name}_on_{cfg.dataset.name}_{current_time}"

    with mlflow.start_run(run_name=run_name):
        # -------------------------
        # 2. Load dataset
        # -------------------------
        X_train, X_test, y_train, y_test, task_type = load_dataset(cfg.dataset)

        # -------------------------
        # 3. Preprocess
        # -------------------------
        X_train_proc, X_test_proc, preprocessor = preprocess_data(X_train, X_test)

        # -------------------------
        # 4. Create base model
        # -------------------------
        base_model = get_model_instance(cfg.model.name, task_type, cfg.model.params)

        # -------------------------
        # 5. Hyperparameter search (GridSearchCV)
        # -------------------------
        if "search" in cfg.train and cfg.train.search.enabled:
            model_name = cfg.model.name.lower()
            param_grid_all = cfg.train.search.param_grid
            param_grid = param_grid_all.get(model_name, {})

            # ✅ Auto-select scoring based on task type
            if task_type == "classification":
                scoring = cfg.train.search.get("scoring", "accuracy")
            else:  # regression
                scoring = cfg.train.search.get("scoring", "neg_mean_squared_error")

            print(f"🔍 Running GridSearchCV for {model_name} with scoring = {scoring}")

            # Run GridSearchCV
            search = GridSearchCV(
                estimator=base_model,
                param_grid=dict(param_grid) if param_grid else {},
                cv=cfg.train.search.cv,
                scoring=scoring,
                n_jobs=-1,
                verbose=2
            )
            search.fit(X_train_proc, y_train)

            # Best model & params
            model = search.best_estimator_
            mlflow.log_params(search.best_params_)
            mlflow.log_param("cv_folds", cfg.train.search.cv)
            mlflow.log_param("scoring_metric", scoring)

        else:
            # Normal training
            model = train_model(cfg.model, X_train_proc, y_train, task_type)
            mlflow.log_params(cfg.model.params)

        # -------------------------
        # 6. Evaluate model (always runs)
        # -------------------------
        metrics, plots = evaluate_model(model, X_test_proc, y_test, task_type)

        # Training accuracy (for classification)
        if task_type == "classification":
            y_train_pred = model.predict(X_train_proc)
            metrics["train_accuracy"] = accuracy_score(y_train, y_train_pred)

        mlflow.log_metrics(metrics)

        # -------------------------
        # 7. Log confusion matrix & ROC (classification)
        # -------------------------
        if task_type == "classification":
            # Confusion matrix
            if "confusion_matrix" in plots:
                cm = plots["confusion_matrix"]
                plt.figure(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
                plt.xlabel("Predicted")
                plt.ylabel("Actual")
                mlflow.log_figure(plt.gcf(), "confusion_matrix.png")
                plt.close()

            # ROC curve for binary classification
            if "roc_curve" in plots:
                fpr, tpr = plots["roc_curve"]
                roc_auc = metrics.get("auc", None)
                plt.figure()
                plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}" if roc_auc else "")
                plt.plot([0, 1], [0, 1], "k--")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend()
                mlflow.log_figure(plt.gcf(), "roc_curve.png")
                plt.close()

        # -------------------------
        # 8. Log model
        # -------------------------
        mlflow.sklearn.log_model(model, "model")
        print("✅ Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
"""





import hydra
from omegaconf import DictConfig, OmegaConf
import mlflow
import mlflow.sklearn
from mlflow import run, system_metrics, trace  
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from datetime import datetime, time

from data.load_data import load_dataset
from preprocessing.preprocess import preprocess_data
from models.train_model import get_model_instance, train_model
from evaluation.evaluate import evaluate_model
import time  
import os  


@hydra.main(config_path="../configs", config_name="reg", version_base=None)
def main(cfg: DictConfig):
    # -------------------------
    # 0. Print config
    # -------------------------
    print("Running with config:")
    print(OmegaConf.to_yaml(cfg))

    # -------------------------
    # 1. Start MLflow
    # -------------------------
    mlflow.set_experiment("training_pipeline")

    # Enable system metrics logging
    system_metrics.enable_system_metrics_logging()

    #mlflow.sklearn.autolog()
    with mlflow.start_run(log_system_metrics=True) as run:
        time.sleep(15)

    print(mlflow.MlflowClient().get_run(run.info.run_id).data)

    # Dynamic run name
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{cfg.model.name}_on_{cfg.dataset.name}_{current_time}"

    with mlflow.start_run(run_name=run_name):
        # -------------------------
        # 2. Load dataset
        # -------------------------
        @trace  #  Log execution trace
        def load_data_fn():
            return load_dataset(cfg.dataset)

        X_train, X_test, y_train, y_test, task_type = load_data_fn()

        # -------------------------
        # 3. Preprocess
        # -------------------------
        @trace
        def preprocess_fn(X_train, X_test, y_train, task_type):
            return preprocess_data(X_train, X_test, y_train,task_type)

        X_train_proc, X_test_proc, y_train_proc, preprocessor = preprocess_fn(X_train, X_test, y_train,task_type)

        # -------------------------
        # 4. Create base model
        # -------------------------
        base_model = get_model_instance(cfg.model.name, task_type, cfg.model.params)

        # -------------------------
        # 5. Hyperparameter search (GridSearchCV)
        # -------------------------
        if "search" in cfg.train and cfg.train.search.enabled:
            model_name = cfg.model.name.lower()
            param_grid_all = cfg.train.search.param_grid
            param_grid = param_grid_all.get(model_name, {})

            if task_type == "classification":
                scoring = cfg.train.search.get("scoring", "accuracy")
            else:
                scoring = cfg.train.search.get("scoring", "neg_mean_squared_error")

            print(f"🔍 Running GridSearchCV for {model_name} with scoring = {scoring}")

            @trace  #  trace hyperparameter search
            def run_gridsearch(estimator, X, y):
                search = GridSearchCV(
                    estimator=estimator,
                    param_grid=dict(param_grid) if param_grid else {},
                    cv=cfg.train.search.cv,
                    scoring=scoring,
                    n_jobs=-1,
                    verbose=2
                )
                search.fit(X, y)
                return search

            search = run_gridsearch(base_model, X_train_proc, y_train_proc)

            model = search.best_estimator_
            print("Best params:", search.best_params_)
            mlflow.log_params(search.best_params_)
            mlflow.log_param("cv_folds", cfg.train.search.cv)
            mlflow.log_param("scoring_metric", scoring)

        else:
            @trace  #  trace normal training
            def train_fn(model_cfg, X, y, task):
                print("Training model without hyperparameter search...")
                print(f"Model params: {model_cfg.params}")
                return train_model(model_cfg, X, y, task)

            model = train_fn(cfg.model, X_train_proc, y_train_proc, task_type)
            mlflow.log_params(cfg.model.params)

        # -------------------------
        # 6. Evaluate model
        # -------------------------
        @trace  #  trace evaluation
        def eval_fn(model, X, y, task):
            return evaluate_model(model, X, y, task)

        metrics, plots = eval_fn(model, X_test_proc, y_test, task_type)

        if task_type == "classification":
            y_train_pred = model.predict(X_train_proc)
            metrics["train_accuracy"] = accuracy_score(y_train_proc, y_train_pred)

        mlflow.log_metrics(metrics)

        # -------------------------
        # 7. Log confusion matrix & ROC
        # -------------------------
        if task_type == "classification":
            if "confusion_matrix" in plots:
                cm = plots["confusion_matrix"]
                plt.figure(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
                plt.xlabel("Predicted")
                plt.ylabel("Actual")
                print("Confusion matrix logged.")
                mlflow.log_figure(plt.gcf(), "confusion_matrix.png")
                plt.close()
                

            if "roc_curve" in plots:
                fpr, tpr = plots["roc_curve"]
                roc_auc = metrics.get("auc", None)
                plt.figure()
                plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}" if roc_auc else "")
                plt.plot([0, 1], [0, 1], "k--")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend()
                print("ROC curve logged.")
                mlflow.log_figure(plt.gcf(), "roc_curve.png")
                plt.close()

        # -------------------------
        # 8. Log model
        # -------------------------
        mlflow.sklearn.log_model(model, "model")
        print("Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
