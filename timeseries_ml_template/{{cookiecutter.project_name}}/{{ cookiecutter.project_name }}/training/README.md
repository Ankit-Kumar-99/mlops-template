# Training Module

## Overview

This module is designed to perform parallelized training and evaluation of time series models (ARIMA and Prophet) for multiple SKUs using Ray or Joblib. The results of the model evaluation are logged using MLflow. This approach ensures efficient utilization of resources and speeds up the training process.

## Features

- **Parallelized Training**: Utilizes Ray or Joblib to parallelize the training and evaluation of ARIMA and Prophet models for multiple SKUs.
- **Model Evaluation**: Compares the performance of ARIMA and Prophet models based on Root Mean Squared Error (RMSE).
- **Configuration-Based**: Reads configuration settings from `config.yml` for dynamic and flexible processing.
- **MLflow Integration**: Logs model parameters and performance metrics to MLflow for easy tracking and comparison.
- **Result Logging**: Saves the evaluation results as a CSV file and logs it as an artifact in MLflow.

## File Structure

- `config.yml`: Configuration file containing settings for data paths, ARIMA model parameters, and MLflow run ID.
- `train.py`: Main script that performs data reading, training, and evaluation of models using Ray or Joblib.

## How Parallelization is Achieved (Ray or Joblib)

Parallelization of model training and evaluation across SKUs is achieved using either Ray for distributed computing or Joblib for multithreaded local execution. The mode of parallelism is controlled via the use_ray flag in the configuration file.

1. **Configuration-Controlled Execution Mode**: The config.yml file contains a flag to control parallelization:
    ```yml
    use_ray: true  # Set to false to use Joblib instead
    ```
This flag is read in the script:
    ```python
    use_ray = config.get("use_ray", False)
    ```
Depending on the flag, Ray or Joblib is used to parallelize model training.

2. **Ray-Based Parallelization**: If use_ray is set to true, Ray is initialized and used to distribute the training tasks across worker nodes.
    ```python
    setup_ray_cluster(num_cpus_per_node=4, num_worker_nodes=1, autoscaling=True)
    ```
Each SKU-model combination is evaluated in parallel using Ray remote tasks:
    ```python
    results_refs = [
    main_train_func_ray.remote(model_type, *train_test_split_data(data, feature_column, target_feature, sku), target_feature, sku)
    for model_type, sku in combinations
    ]
    results = ray.get(results_refs)
    shutdown_ray_cluster()
    ```
Ray handles the execution asynchronously across available CPUs, enabling efficient distributed processing.

3. **Joblib-Based Parallelization**:If use_ray is set to false, the script uses Joblib for multithreaded parallelism:
    ```python
    results = Parallel(n_jobs=-1, backend="threading")(
    delayed(main_train_func)(model_type, *train_test_split_data(data, feature_column, target_feature, sku), target_feature, sku)
    for model_type, sku in combinations
    )
    ```
Joblib’s threading backend allows multiple model evaluations to be executed in parallel on local CPU cores.

4. **Result Aggregation**: After parallel execution (via Ray or Joblib), the results are aggregated to determine the best-performing model for each SKU:
    ```python
    results_df = pd.DataFrame({
        'SKU': skus,
        'Best Model': best_models,
        'ARIMA RMSE': arima_rmse_list,
        'Prophet RMSE': prophet_rmse_list
    })

    results_csv_path = "/tmp/results.csv"
    results_df.to_csv(results_csv_path, index=False)
    mlflow.log_artifact(results_csv_path, artifact_path="forecast_results")
    ```

## How to Use

1. **Set Up Configuration**: Ensure that the `config.yml` file is properly set up with the necessary configuration settings such as data paths, ARIMA model parameters, and MLflow run ID,
and runtime flags for use_ray.
2. **Install Dependencies**: Install the required dependencies including Ray, MLflow, Prophet, Joblib and evidently.
    ```bash
    pip install ray mlflow prophet evidently pandas numpy Joblib 
    ```

3. **Run the Script**: Execute the `parallel_model_train.py` script to start the forecasting process.
    ```bash
    python parallel_model_train.py
    ```

4. **View Results**: After the script execution, the results will be logged in MLflow or output location. You can view the performance metrics and the best model for each SKU in the MLflow UI.

## Example

Here's an example of how you can utilize the `main_forecast_all_skus` function:
```python
if __name__ == "__main__":
    results_df = main_forecast_all_skus()
    print(results_df)
    ```

