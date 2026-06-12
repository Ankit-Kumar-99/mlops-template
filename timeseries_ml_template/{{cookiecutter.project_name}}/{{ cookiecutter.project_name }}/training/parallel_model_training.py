import os
import mlflow
from {{ cookiecutter.project_name }}.ingestion.ingest import read_data
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_squared_error
import ray
from ray.util.spark import setup_ray_cluster,shutdown_ray_cluster
from {{ cookiecutter.project_name }}.utils.helpers import get_root_dir, read_config,get_current_mlflow_run_id,get_storage_output_path
from joblib import Parallel, delayed, parallel_backend
from datetime import datetime
from dateutil.relativedelta import relativedelta

def setup_ray_cluster(num_cpus_per_node=4, num_worker_nodes=1, autoscaling=True):
    """
    Initialize Ray cluster with specified resources
    """
    ray.init(ignore_reinit_error=True)
    print("Ray initialized with", num_worker_nodes, "worker nodes and", num_cpus_per_node, "CPUs per node.")

   
def shutdown_ray_cluster():
    """
    Shut down Ray cluster
    """
    ray.shutdown()
    print("Ray cluster shut down.")

def train_test_split_data(data,feature_column, target_feature, product):
    """
    Split data into training and timeseries datasets based on dates.
    """
    
    data[target_feature] = data[target_feature].astype(float)  # Ensure target feature is float
    dataset = data[data[feature_column].isin([product])]
    # Determine latest date in dataset
    latest_date = dataset['date'].max()

    # Calculate the cutoff for the last 3 months
    test_start_date = latest_date - relativedelta(months=3)

    # Split dynamically
    train_data = dataset[dataset['date'] < test_start_date]
    test_data = dataset[dataset['date'] >= test_start_date]
    train_data.set_index('date', inplace=True)
    test_data.set_index('date', inplace=True)
    return train_data[[target_feature]], test_data[[target_feature]]


def arima_forecast(train, test, target_feature):
    """ Perform ARIMA forecasting """
    model = ARIMA(train[target_feature], order=(2,0,1))
    model_fit = model.fit()
    predictions = model_fit.forecast(steps=len(test))
    return predictions, test[target_feature]

def prophet_forecast(train, test, target_feature):
    """ Perform Prophet forecasting """
    df_train = pd.DataFrame({'ds': train.index, 'y': train[target_feature].values})
    model = Prophet()
    model.fit(df_train)
    future = pd.DataFrame({'ds': test.index})
    forecast = model.predict(future)
    predictions = forecast['yhat'].values
    return predictions, test[target_feature]

def main_train_func(model_type, train, test, target_feature, sku):
    """ Train and evaluate a forecasting model (ARIMA or Prophet) on given data. """
    if model_type == 'ARIMA':
        predictions, actuals = arima_forecast(train, test, target_feature)
    elif model_type == 'Prophet':
        predictions, actuals = prophet_forecast(train, test, target_feature)
    else:
        raise ValueError("Invalid model type")

    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    return sku, model_type, rmse

@ray.remote
def main_train_func_ray(model_type, train, test, target_feature, sku):
    """ Remote Ray version of main_train_func for parallel processing. """
    return main_train_func(model_type, train, test, target_feature, sku)

def main_forecast_all_skus(config):
    """Perform forecasting for all SKUs using ARIMA and Prophet models,
    either in parallel using Ray or joblib.
    This function reads preprocessed data, splits it into train/test sets,
    forecasts using both models, and evaluates using RMSE. Best models are selected
    for each SKU.
    Returns
    -------
    results_df : pandas.DataFrame
        DataFrame containing SKU-wise model performance and best model.
    """
    storage_output_path=get_storage_output_path()
    data = read_data(f"/{storage_output_path}/{config['output_data']['preprocessed']}") 
    data['date'] = pd.to_datetime(data['date'])
    feature_column = config["feature_columns"]
    target_feature = config["target_columns"]
    sku_list = data[feature_column].unique().tolist()
    model_types = ['ARIMA', 'Prophet']
    combinations = [(model_type, sku) for model_type in model_types for sku in sku_list]
    results = []

    ray_tuning = config.get("ray_tuning", False)

    if ray_tuning:
        # Run training jobs in parallel using Ray
        setup_ray_cluster(num_cpus_per_node=4, num_worker_nodes=1, autoscaling=True)
        results_refs = [
            main_train_func_ray.remote(model_type, *train_test_split_data(data, feature_column, target_feature, sku), target_feature, sku)
            for model_type, sku in combinations
        ]
        results = ray.get(results_refs)
        shutdown_ray_cluster()
    else:
        # Run jobs in parallel using joblib
        results = Parallel(n_jobs=-1,backend="threading")(
            delayed(main_train_func)(model_type, *train_test_split_data(data, feature_column, target_feature, sku), target_feature, sku)
            for model_type, sku in combinations
        
        )
    # Organize RMSE results and determine best model per SKU
    results_dict = {}
    for sku, model_type, rmse in results:
        if sku not in results_dict:
            results_dict[sku] = {}
        results_dict[sku][model_type] = rmse

    best_models = [(sku, min(rmses, key=rmses.get), rmses.get('ARIMA', None), rmses.get('Prophet', None)) for sku, rmses in results_dict.items()]
    results_df = pd.DataFrame(best_models, columns=['SKU', 'Best Model', 'ARIMA RMSE', 'Prophet RMSE'])
    # save preprocessed data 
    storage_output_path=get_storage_output_path()
    os.makedirs(storage_output_path, exist_ok=True)
    results_df.to_csv(f"/{storage_output_path}/{config['output_data']['result_data']}", index=False)
   
    print(results_df)
    return results_df
    # get run_id and log the parameters and metrics to mlflow
    mlflow_run_id=get_current_mlflow_run_id()
    if mlflow_run_id != None:
        with mlflow.start_run(run_id=mlflow_run_id):  
            mlflow.log_param("p", config["Arima_order"]["p"])
            mlflow.log_param("d", config["Arima_order"]["d"])
            mlflow.log_param("q", config["Arima_order"]["q"])
 
            mlflow.log_metric("arima_rmse", results_df['ARIMA RMSE'][0])
            mlflow.log_metric("prophet_rmse", results_df['Prophet RMSE'][0])
    return results_df

if __name__ == "__main__":
    config = read_config()
    main_forecast_all_skus(config)
