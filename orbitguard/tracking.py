from pathlib import Path


def log_run(report: dict, checkpoint: Path, evaluation: Path):
    import mlflow

    channel = report["channel"]
    model_name = f"orbitguard-{channel}"
    mlflow.set_experiment("OrbitGuard")
    with mlflow.start_run(run_name=model_name):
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
        mlflow.register_model(mlflow.get_artifact_uri("detector"), model_name)
