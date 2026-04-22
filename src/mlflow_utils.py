import mlflow


def setup_mlflow(tracking_dir, experiment_name):
    mlflow.set_tracking_uri(f"file://{tracking_dir}")
    mlflow.set_experiment(experiment_name)


def log_experiment(run_name, params, metrics, artifact_paths=None, tags=None):
    with mlflow.start_run(run_name=run_name):
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact_paths:
            for path in artifact_paths:
                mlflow.log_artifact(path)
