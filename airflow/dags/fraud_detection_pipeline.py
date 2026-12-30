
from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_DIR = "/opt/airflow/project"

default_args = {
    "owner": "fraud-detection-team",
    "depends_on_past": False,
    "retries": 1,
}

with DAG(
    dag_id="fraud_detection_ml_pipeline",
    description="End-to-end credit card fraud detection ML lifecycle",
    default_args=default_args,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["fraud-detection", "machine-learning"],
) as dag:

    preprocess_data = BashOperator(
        task_id="preprocess_data",
        bash_command=f"cd {PROJECT_DIR} && python -m src.data_preprocessing",
    )

    verify_preprocessing = BashOperator(
        task_id="verify_preprocessing",
        bash_command=f"cd {PROJECT_DIR} && python -m src.verify_preprocessing",
    )

    train_models = BashOperator(
        task_id="train_models",
        bash_command=f"cd {PROJECT_DIR} && python -m src.train",
    )

    evaluate_validation = BashOperator(
        task_id="evaluate_validation",
        bash_command=f"cd {PROJECT_DIR} && python -m src.evaluate",
    )

    evaluate_final_test = BashOperator(
        task_id="evaluate_final_test",
        bash_command=f"cd {PROJECT_DIR} && python -m src.evaluate_test",
    )

    register_model = BashOperator(
        task_id="register_model",
        bash_command=f"cd {PROJECT_DIR} && python -m src.register_model",
    )

    (
        preprocess_data
        >> verify_preprocessing
        >> train_models
        >> evaluate_validation
        >> evaluate_final_test
        >> register_model
    )
