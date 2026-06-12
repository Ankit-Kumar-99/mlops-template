import pandas as pd
from typing import List, Dict, Optional
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import ColumnDriftMetric
from evidently.options.data_drift import DataDriftOptions
from sklearn import datasets
import json
from evidently.calculations.stattests import PossibleStatTestType
import pandas as pd
import yaml
from dateutil.relativedelta import relativedelta
from {{ cookiecutter.project_name }}.utils.helpers import get_root_dir, read_config,get_current_mlflow_run_id,get_storage_output_path
from datetime import datetime
import os

def detect_drift(
    current_data: pd.DataFrame,
    reference_data: pd.DataFrame,
    report_name: str = "data_drift_report",
    columns: Optional[List[str]] = None,
    drift_share: float = 0.5,
    stattest: Optional[PossibleStatTestType] = None,
    cat_stattest: Optional[PossibleStatTestType] = None,
    num_stattest: Optional[PossibleStatTestType] = None,
    text_stattest: Optional[PossibleStatTestType] = None,
    per_column_stattest: Optional[Dict[str, PossibleStatTestType]] = None,
    stattest_threshold: Optional[float] = None,
    cat_stattest_threshold: Optional[float] = None,
    num_stattest_threshold: Optional[float] = None,
    text_stattest_threshold: Optional[float] = None,
    per_column_stattest_threshold: Optional[Dict[str, float]] = None
):
    """
    Generates an Evidently Data Drift report with customizable drift detection methods.

    Parameters:
    - current_data (pd.DataFrame): Current dataset.
    - reference_data (pd.DataFrame): Reference dataset.
    - report_name (str): Base name for report files.
    - columns (Optional[List[str]]): Specific columns to test for drift.
    - embeddings (Optional[List[str]]): Columns containing embeddings.
    - embeddings_drift_method (Optional[Dict[str, DriftMethod]]): Drift methods for embeddings.
    - drift_share (Optional[float]): Threshold for overall dataset drift.
    - stattest (Optional[PossibleStatTestType]): Global stat test method.
    - cat_stattest (Optional[PossibleStatTestType]): Stat test for categorical features.
    - num_stattest (Optional[PossibleStatTestType]): Stat test for numerical features.
    - text_stattest (Optional[PossibleStatTestType]): Stat test for text features.
    - per_column_stattest (Optional[Dict[str, PossibleStatTestType]]): Stat test per column.
    - stattest_threshold (Optional[float]): Global threshold for drift tests.
    - cat_stattest_threshold (Optional[float]): Threshold for categorical drift tests.
    - num_stattest_threshold (Optional[float]): Threshold for numerical drift tests.
    - text_stattest_threshold (Optional[float]): Threshold for text drift tests.
    - per_column_stattest_threshold (Optional[Dict[str, float]]): Thresholds per column.
    """

    # Define Evidently drift options
    drift_options = DataDriftOptions(
        drift_share=drift_share,
        stattest=stattest,
        cat_stattest=cat_stattest,
        num_stattest=num_stattest,
        text_stattest=text_stattest,
        per_column_stattest=per_column_stattest,
        stattest_threshold=stattest_threshold,
        cat_stattest_threshold=cat_stattest_threshold,
        num_stattest_threshold=num_stattest_threshold,
        text_stattest_threshold=text_stattest_threshold,
        per_column_stattest_threshold=per_column_stattest_threshold,
    )

    # Define Data Drift Report with options
    metrics = [DataDriftPreset()]

    # Add custom per-column drift methods if provided
    if per_column_stattest:
        for column, method in per_column_stattest.items():
            threshold = per_column_stattest_threshold.get(column, None) if per_column_stattest_threshold else None
            metrics.append(ColumnDriftMetric(column_name=column, stattest=method, stattest_threshold=threshold))

    # Create and run the report
    data_drift_report = Report(metrics=metrics)
    data_drift_report.run(
        current_data=current_data if columns is None else current_data[columns],
        reference_data=reference_data if columns is None else reference_data[columns],
        column_mapping=None
    )
    data_drift_report
    storage_output_path = get_storage_output_path() 
    os.makedirs(storage_output_path, exist_ok=True)
    # Define the file paths
    report_name = f"timeseries_drift_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    html_path = os.path.join(storage_output_path, f"{report_name}.html")
    json_path = os.path.join(storage_output_path, f"{report_name}.json")

    data_drift_report.save_html(html_path)
    data_drift_report.save_json(json_path)

    print(f"Reports saved: {html_path}, {json_path}")

    # Display the report
    data_drift_report.show()
    # Display the report in the browser

def run_drift_detection():
    config = read_config()
    # Load dataset
    storage_output_path = get_storage_output_path()
    dataset = pd.read_csv(f"/{storage_output_path}/{config['output_data']['preprocessed']}")
    dataset['date'] = pd.to_datetime(dataset['date'])

    # Dynamic window: last 3 months of data as current
    latest_date = dataset['date'].max()
    reference_start_date = latest_date - relativedelta(months=3)

    current_data = dataset[(dataset['date'] >= reference_start_date) & (dataset['date'] <= latest_date)]
    reference_data = dataset[dataset['date'] < reference_start_date]

    # Fetch columns for drift detection
    drift_columns = config.get("feature_columns_datadrift", [])

    # Read drift settings from config
    drift_config = config.get("column_drift_settings", {})
    dist_types = drift_config.get("distribution_type", {})
    stattest_map = drift_config.get("stattest", {})
    threshold_map = drift_config.get("threshold", {})

    # Create column → type map
    column_type_map = {
        col: dist_type
        for dist_type, cols in dist_types.items()
        for col in cols
    }

    # Dynamically assign stat test & threshold per column
    custom_per_column_tests = {
        col: stattest_map.get(column_type_map.get(col, "numerical"), "wasserstein")
        for col in drift_columns
    }

    custom_thresholds = {
        col: threshold_map.get(column_type_map.get(col, "numerical"), 0.05)
        for col in drift_columns
    }

    detect_drift(
        current_data,
        reference_data,
        report_name="timeseries_drift_custom",
        columns=drift_columns,
        per_column_stattest=custom_per_column_tests,
        per_column_stattest_threshold=custom_thresholds
    )

# Example Usage
if __name__ == "__main__":
    run_drift_detection(config)