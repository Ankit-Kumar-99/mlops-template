import os
import mlflow
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score

from mlops_classification_template.ingestion.ingest import read_data
from mlops_classification_template.utils.helpers import (
    get_storage_output_path,
    read_config,
    get_current_mlflow_run_id,
    load_mlflow_model
)


def make_prediction(model, input_data):
    return model.predict(input_data)


def main_prediction(config=None):

    if config is None:
        config = read_config()

    output_storage_path = get_storage_output_path()
    mlflow_run_id = get_current_mlflow_run_id()

    # -----------------------------
    # Load model
    # -----------------------------
    if mlflow_run_id:
        model = load_mlflow_model("classification")
    else:
        model = joblib.load(
            f"/{output_storage_path}/{config['output_data']['model']}"
        )

    # -----------------------------
    # Load data
    # -----------------------------
    data = read_data(
        f"/{output_storage_path}/{config['output_data']['test_data']}"
    )

    # Remove unwanted index column
    data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

    target_column = config['target_column']

    X_test = data.drop(target_column, axis=1)
    y_test = data[target_column]

    # -----------------------------
    # Align features with training
    # -----------------------------
    if hasattr(model, "feature_names_in_"):
        X_test = X_test[model.feature_names_in_]

    print("Final feature set:", X_test.columns.tolist())
    print("Feature count:", X_test.shape[1])

    # -----------------------------
    # Prediction
    # -----------------------------
    predictions = make_prediction(model, X_test)
    predictions_df = pd.DataFrame(predictions, columns=["Prediction"])

    # -----------------------------
    # Save predictions
    # -----------------------------
    output_path = f"/{output_storage_path}/{config['output_data']['result_data']}"
    predictions_df.to_csv(output_path, index=False)

    print(predictions_df.head())

    # -----------------------------
    # Accuracy (safe fix)
    # -----------------------------
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy}")

    # -----------------------------
    # MLflow logging
    # -----------------------------
    if mlflow_run_id:
        with mlflow.start_run(run_id=mlflow_run_id):
            mlflow.log_metric("accuracy", accuracy)


if __name__ == "__main__":
    main_prediction()