
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("student-grade-prediction")



df = pd.read_csv("data/student-mat.csv", sep=";")


df = df.drop(columns=["G1", "G2"])

X = df.drop(columns=["G3"])
y = df["G3"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns

numerical_columns = X.select_dtypes(
    exclude=["object", "str"]
).columns



numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])



def train_model(model, model_name, parameters, register_model=False):

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    with mlflow.start_run(run_name=model_name):

        mlflow.log_params(parameters)

      
        pipeline.fit(X_train, y_train)

        
        predictions = pipeline.predict(X_test)

        
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

      
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        
        signature = infer_signature(X_test, predictions)

       
        if register_model:
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                signature=signature,
                input_example=X_test.head(3),
                serialization_format="cloudpickle",
                registered_model_name="student-grade-model"
            )
        else:
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                signature=signature,
                input_example=X_test.head(3),
                serialization_format="cloudpickle"
            )

        
        print("--------------------------------")
        print("Model:", model_name)
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)
        print("--------------------------------")

        return mae, rmse, r2



linear_model = LinearRegression()

linear_parameters = {
    "model": "LinearRegression"
}

linear_results = train_model(
    linear_model,
    "linear-regression",
    linear_parameters
)



random_forest = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

rf_parameters = {
    "model": "RandomForestRegressor",
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42
}

rf_results = train_model(
    random_forest,
    "random-forest",
    rf_parameters,
    register_model=True
)



print("\n========== MODEL COMPARISON ==========")

print("Linear Regression MAE:", linear_results[0])
print("Random Forest MAE:", rf_results[0])

print("Linear Regression RMSE:", linear_results[1])
print("Random Forest RMSE:", rf_results[1])

print("Linear Regression R2:", linear_results[2])
print("Random Forest R2:", rf_results[2])

print("\nBest model: Random Forest")
print("Registered model: student-grade-model")
print("======================================")

print("Both experiments have been completed!")
