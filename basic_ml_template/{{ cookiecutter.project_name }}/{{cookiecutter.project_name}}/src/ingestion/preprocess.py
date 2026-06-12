import pandas as pd
import json
from {{ cookiecutter.project_name }}.src.utils.helpers import read_config
from {{ cookiecutter.project_name }}.src.ingestion.ingest import read_data
from {{ cookiecutter.project_name }}.src.utils.datadrift import detect_drift


def main_ingestion(config=None):
    """
    Main function to perform data ingestion and preprocessing.

    This function serves as the main entry point for performing data ingestion
    and preprocessing for the specified model. It reads the configuration using
    the `read_config` function and prints the model name for which data ingestion
    and preprocessing is being performed. Users can customize this function to
    include specific data ingestion and preprocessing steps as needed.

    Parameters:
    config (dict, optional): A dictionary containing configuration parameters. If not provided,
                             the configuration will be read from the default configuration file
                             using the `read_config` function.

    Usage:
    Call this function to start the data ingestion and preprocessing process. The configuration
    parameters will be read, and you can add your custom data ingestion and preprocessing steps
    within this function.

    
    Note:
    Ensure that the configuration file is correctly set up and the `read_config` function
    is working as expected before calling this function.

    If running as a script, the function will be executed automatically.
 
    
    """

    # reading input data
    #data = read_data(f"/Volumes/{config['mlops_catalog']}/{config['mlops_b_schema']}/{config['mlops_b_volume']}/{config['input_file_path']}")
    data = read_data(f"/dbfs/{config['input_file_path']}")
    data = preprocess(data)

    # save preprocessed data 
    storage_output_path=get_storage_output_path()
    # Ensure the output directory exists
    os.makedirs(f"/dbfs/{storage_output_path}", exist_ok=True)

    data.to_csv(f"{storage_output_path}/{config['output_data']['preprocessed']}") 

    # Splitting data for datadrift    
    train_data, test_data = train_test_split(data, test_size=0.5, random_state=42)
    train_data.to_csv(f"{storage_output_path}/{config['output_data']['train_data']}")
    test_data.to_csv(f"{storage_output_path}/{config['output_data']['test_data']}")
    print(f"current and reference dataset saved at /{storage_output_path}/{config['output_data']}")
    
if __name__ == "__main__":
    main_ingestions()
