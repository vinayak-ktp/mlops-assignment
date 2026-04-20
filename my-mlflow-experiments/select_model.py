import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")


def select_best_model():
    client = MlflowClient()
    experiment = client.get_experiment_by_name("my_fraud_models")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.auc_pr DESC"]
    )
    best = runs[0]
    print(f"Best run: {best.info.run_id}")
    print(f"AUC-PR: {best.data.metrics['auc_pr']:.4f}")
    print(f"AUC-ROC: {best.data.metrics['auc_roc']:.4f}")
    print(f"Params: {best.data.params}")

    versions = client.search_model_versions("name='my_fraud_detector'")
    best_version = next(v for v in versions if v.run_id == best.info.run_id)
    client.transition_model_version_stage(
        name="my_fraud_detector",
        version=best_version.version,
        stage="Staging"
    )
    print(f"Model version {best_version.version} transitioned to Staging.")


select_best_model()
