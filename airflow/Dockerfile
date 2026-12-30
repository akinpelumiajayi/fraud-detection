
FROM apache/airflow:2.10.5-python3.11

USER root

# XGBoost requires the GNU OpenMP runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Install ML dependencies using Airflow's official constraints.
# Pandas 2.1.4 is required by Airflow 2.10.5 constraints.
RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt" \
    pandas==2.1.4 \
    scikit-learn==1.5.2 \
    joblib==1.4.2 \
    xgboost==2.1.3 \
    matplotlib==3.9.2