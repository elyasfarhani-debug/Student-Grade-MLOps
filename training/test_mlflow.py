import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("student-grade-prediction")

with mlflow.start_run(run_name="test-run"):

    mlflow.log_param("model", "test")

    mlflow.log_metric("MAE", 1.5)

    print("Run logged successfully!")