import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import mlflow
import mlflow.sklearn

df = pd.read_csv("data/train.csv")

df["datetime"] = pd.to_datetime(df["datetime"])
df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month
df["day"] = df["datetime"].dt.day
df["hour"] = df["datetime"].dt.hour
df["dayofweek"] = df["datetime"].dt.dayofweek

target = "count"
drop_cols = ["datetime", "count", "casual", "registered"]
X = df.drop(columns=drop_cols)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

params = {
    "n_estimators": 200,
    "random_state": 42,
    "n_jobs": -1
}

model = RandomForestRegressor(**params)
model.fit(X_train, y_train)

pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)


# Local Tracking folder

mlflow.set_experiment("Bike-demand-model")

with mlflow.start_run(run_name = "RandomForest-baseline"):

    # Log parameters
    mlflow.log_params(params)

    # Log metrics
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)

    print("==== Baseline Results ====")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")

    # Log artifact
    mlflow.log_artifact("data/train.csv")

    # Log model
    mlflow.sklearn.log_model(model, "model")

    # tags
    mlflow.set_tag("dataset", "bike_sharing_train.csv")
    mlflow.set_tag("model_type", "RandomForestRegressor")

    
