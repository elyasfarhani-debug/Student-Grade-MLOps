import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")

model = mlflow.sklearn.load_model(
    "models:/student-grade-model@champion"
)

print("Champion loaded successfully")