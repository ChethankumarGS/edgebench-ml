"""Airflow DAG wrapper around the same pipeline.

Not executed in this repo's tests or CI (Airflow is not a dependency).
Needs `apache-airflow` to import.
"""
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from edgebench.pipeline import run

with DAG("edgebench_nightly", start_date=datetime(2026, 1, 1), schedule="@daily", catchup=False) as dag:
    for model in ("mlp", "cnn"):
        PythonOperator(task_id=f"bench_{model}", python_callable=run,
                       op_kwargs={"model_name": model, "out_dir": f"out/{model}"})
