
import mlflow
import mlflow.sklearn


mlflow.set_tracking_uri("http://127.0.0.1:5000")


model = mlflow.sklearn.load_model(
    "models:/student-grade-model@champion"
)

print("Champion model loaded successfully!")

# Test a prediction
import pandas as pd

sample = pd.read_csv("data/student-mat.csv", sep=";")

sample = sample.drop(columns=["G1", "G2", "G3"])

sample = sample.head(1)

prediction = model.predict(sample)

print("Predicted final grade:", prediction[0])
