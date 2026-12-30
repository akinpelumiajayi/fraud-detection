# Real-Time Fraud Detection ML Platform

An end-to-end machine learning platform for detecting fraudulent credit card transactions using machine learning, real-time streaming, workflow orchestration, and interactive monitoring.

The project combines a machine learning pipeline with Apache Kafka, PostgreSQL, FastAPI, Streamlit, and Apache Airflow to demonstrate how a fraud detection system can operate in both batch and real-time environments.

## Key Features

- **Machine Learning:** Train and evaluate Logistic Regression, Random Forest, and XGBoost models.
- **Data Processing:** Data preprocessing, validation, feature transformation, and exploratory data analysis.
- **Model Evaluation:** Validation metrics, confusion matrices, precision-recall curves, and threshold selection.
- **Real-Time Streaming:** Apache Kafka producer and consumer for processing incoming transactions.
- **Fraud Classification:** Classify transactions as fraudulent or legitimate.
- **Database Integration:** Store processed transactions and prediction results in PostgreSQL.
- **REST API:** FastAPI integration for model prediction and application access.
- **Interactive Dashboard:** Streamlit dashboard for monitoring transaction activity and fraud detection results.
- **Workflow Orchestration:** Apache Airflow DAG for automating preprocessing, training, evaluation, and model registration.
- **Containerization:** Docker and Docker Compose for running application services.

## Architecture

```text
                  Transaction Data
                         |
                         v
                  Data Preprocessing
                         |
                         v
                  Data Validation
                         |
                         v
                   Model Training
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
          Logistic    Random      XGBoost
         Regression   Forest       Model
             |           |           |
             +-----------+-----------+
                         |
                         v
                  Model Evaluation
                         |
                         v
                  Model Registration
                         |
                         v
                   Fraud Detection
                         |
              +----------+----------+
              |                     |
              v                     v
         Apache Kafka          FastAPI
              |
              v
         Kafka Consumer
              |
              v
        Fraud Prediction
              |
              v
          PostgreSQL
              |
              v
       Streamlit Dashboard
```

Apache Airflow orchestrates the machine learning workflow, while Kafka supports real-time transaction processing.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Plotly |
| Streaming | Apache Kafka |
| Message Broker | Kafka |
| Database | PostgreSQL |
| API | FastAPI |
| Dashboard | Streamlit |
| Orchestration | Apache Airflow |
| Containerization | Docker, Docker Compose |
| Model Persistence | Joblib |

## Project Structure

```text
fraud-detection-ml/
│
├── airflow/
│   ├── dags/
│   │   └── fraud_detection_pipeline.py
│   ├── config/
│   ├── Dockerfile
│   └── requirements.txt
│
├── api/
│   ├── main.py
│   └── __init__.py
│
├── dashboard/
│   ├── app.py
│   └── db_connection.py
│
├── database/
│   ├── db.py
│   ├── test_connection.py
│   └── test_write.py
│
├── kafka/
│   └── docker-compose.kafka.yml
│
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── data_validation.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── evaluate_test.py
│   ├── predict.py
│   ├── register_model.py
│   ├── train.py
│   └── verify_preprocessing.py
│
├── streaming/
│   ├── producer.py
│   └── consumer.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── evaluation/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
└── .gitignore
```

## Prerequisites

Install the following before running the project:

- Python 3.11
- Docker Desktop
- Docker Compose
- Git

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd fraud-detection-ml
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Configure the database, Kafka, and other required application settings according to your Docker Compose configuration.

**Important:** Never commit `.env` files, credentials, passwords, or API keys to GitHub.

## Running the Application

### 1. Start infrastructure services

Start the services defined in Docker Compose:

```bash
docker compose up -d
```

Check running containers:

```bash
docker compose ps
```

Validate the Docker Compose configuration:

```bash
docker compose config --quiet
```

### 2. Run the machine learning pipeline

Run preprocessing:

```bash
python -m src.data_preprocessing
```

Train the models:

```bash
python -m src.train
```

Evaluate model performance:

```bash
python -m src.evaluate
```

Run final test evaluation:

```bash
python -m src.evaluate_test
```

Register the selected model:

```bash
python -m src.register_model
```

### 3. Start real-time transaction streaming

Start the Kafka producer:

```bash
python -m streaming.producer
```

The producer publishes transaction messages to the Kafka `transactions` topic.

Start the consumer in another terminal:

```bash
python -m streaming.consumer
```

The consumer reads incoming transactions, performs fraud classification, and stores prediction results in PostgreSQL.

### 4. Start the FastAPI application

```bash
uvicorn api.main:app --reload
```

Access the API documentation through:

```text
http://localhost:8000/docs
```

### 5. Start the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

Open the dashboard at:

```text
http://localhost:8501
```

### 6. Monitor the Airflow pipeline

Access the Airflow web interface through the port configured in Docker Compose.

The Airflow DAG automates the machine learning workflow, including:

- Data preprocessing
- Data verification
- Model training
- Validation evaluation
- Final test evaluation
- Model registration

## Machine Learning Models

Three classification algorithms are implemented:

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification model |
| Random Forest | Ensemble-based classification |
| XGBoost | Gradient boosting classification |

Model evaluation includes:

- Precision
- Recall
- F1-score
- Confusion matrix
- Precision-recall curves
- Classification threshold analysis

The evaluation process separates validation and final test evaluation to reduce the risk of data leakage.

## Real-Time Fraud Detection

The streaming pipeline uses Kafka to process transactions.

**Processing flow:**

1. The producer generates transaction messages.
2. Kafka receives messages on the `transactions` topic.
3. The consumer retrieves incoming transactions.
4. The trained model classifies transactions.
5. Predictions are stored in PostgreSQL.
6. The dashboard displays transaction statistics and fraud detection results.

## Example Streaming Results

A demonstration run successfully processed 20 transactions.

| Metric | Result |
|---|---:|
| Total transactions in database | 50 |
| Fraudulent transactions | 20 |
| Legitimate transactions | 30 |
| Transactions processed in demo run | 20 |
| Records inserted in demo run | 20 |

These are demonstration results, not a measure of real-world model performance.

## Database

PostgreSQL stores transaction records and their associated prediction labels.

Example prediction labels:

- `fraud`
- `legitimate`

The database supports transaction monitoring and dashboard reporting.

## Dashboard

The Streamlit dashboard provides visibility into fraud detection activity, including:

- Total transaction count
- Fraudulent transaction count
- Legitimate transaction count
- Transaction classification
- Recent transaction records

## Testing and Validation

The following checks have been performed during development:

| Check | Result |
|---|---|
| Docker Compose configuration | Passed |
| Python dependency validation | Passed |
| Kafka producer execution | Successful |
| Kafka transaction publishing | Successful |
| Consumer processing | 20 records processed |
| PostgreSQL insertion | 20 records inserted |
| Prediction distribution | 20 fraud / 30 legitimate |

Dependency validation:

```bash
python -m pip check
```

Expected output:

```text
No broken requirements found.
```

## Future Improvements

- Add model performance monitoring.
- Implement automated model retraining.
- Introduce model drift detection.
- Add authentication and authorization to the API.
- Improve streaming throughput and fault tolerance.
- Implement automated integration testing.
- Add CI/CD using GitHub Actions.
- Deploy the platform to a cloud environment.

## Security

- Environment variables are stored outside source control.
- Virtual environments and generated files are excluded from Git.
- Database credentials should be configured securely.
- Production deployments should use appropriate authentication and access controls.

## Author

Developed as an end-to-end Machine Learning Engineering project demonstrating fraud detection, model development, real-time data streaming, database integration, workflow orchestration, and application monitoring.

---

**Note:** This project is intended for educational and demonstration purposes. Model predictions should not be treated as a production financial fraud prevention system without further validation.