import os
from pathlib import Path


def log_run(report: dict, checkpoint: Path, evaluation: Path):
    import mlflow
    from mlflow.exceptions import MlflowException

    # MLflow's run links use emoji that legacy Windows output encodings cannot print.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    channel = report["channel"]
    model_name = f"orbitguard-{channel}"
    mlflow.set_experiment("OrbitGuard")
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params({"channel": channel, "mission": report["mission"], **report["settings"]})
        mlflow.set_tag("orbitguard.model_version", report["model_version"])
        mlflow.log_metrics(
            {
                f"{method}.{metric}": value
                for method, metrics in report["metrics"].items()
                for metric, value in metrics.items()
                if value is not None
            }
        )
        mlflow.log_artifact(str(checkpoint), artifact_path="detector")
        mlflow.log_artifact(str(evaluation))
        client = mlflow.MlflowClient()
        try:
            client.create_registered_model(model_name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        client.create_model_version(
            name=model_name,
            source=mlflow.get_artifact_uri("detector"),
            run_id=run.info.run_id,
        )
