# SecureBank Fraud Detection MLOps Pipeline

## Overview
This project implements an end-to-end Machine Learning Operations (MLOps) pipeline for a fraud detection model at SecureBank. The pipeline is divided into three core phases:
1. **Data Versioning & Pipeline:** Using **DVC** to generate, clean, and version datasets.
2. **Experiment Tracking & Registry:** Using **MLflow** to track model experiments, log metrics/parameters, and promote the best-performing model to Staging.
3. **Model Serving:** Using **FastAPI** to serve the trained model via RESTful endpoints for real-time and batch predictions.

## Project Structure
```text
mlops-fraud-project/
│
├── my-fraud-pipeline/         # Phase 1: DVC Data Pipeline
│   ├── data/                  # Contains raw.csv, clean.csv, and .dvc tracking files
│   ├── create_data.py         # Generates synthetic transaction data
│   ├── clean_data.py          # Cleans data (removes negative amounts)
│   └── dvc.yaml               # DVC pipeline definition
│
├── my-mlflow-experiments/     # Phase 2: MLflow Tracking
│   ├── train_models.py        # Trains and logs Logistic Regression & Random Forest models
│   ├── select_model.py        # Selects the best model (by AUC-PR) and moves to Staging
│   └── mlflow.db              # SQLite backend for MLflow tracking (Git ignored)
│
├── my-fraud-api/              # Phase 3: FastAPI Serving
│   ├── app.py                 # FastAPI application with /health, /predict, etc.
│   └── test_api.py            # Client script to test the API endpoints
│
├── requirements.txt           # Project dependencies
└── README.md                  # This file
```

## Prerequisites
Ensure you have the following installed:
* Python 3.8+
* Git

## Installation
1. Clone the repository and navigate to the project root.
   ```bash
   git clone https://github.com/vinayak-ktp/mlops-assignment.git mlops-fraud-project
   cd mlops-fraud-project
   ```
2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Phase 1: Data Pipeline (DVC)
Manage and version the dataset pipeline using Data Version Control.

1. Navigate to the pipeline directory:
   ```bash
   cd my-fraud-pipeline
   ```
2. Generate the initial raw data:
   ```bash
   python create_data.py
   ```
3. Run the DVC pipeline (this automatically runs `clean_data.py` based on `dvc.yaml`):
   ```bash
   dvc repro
   ```
4. View the pipeline Directed Acyclic Graph (DAG):
   ```bash
   dvc dag
   ```

---

## Phase 2: Experiment Tracking (MLflow)
Train multiple candidate models and automatically select the best one based on the Area Under the Precision-Recall Curve (AUC-PR).

1. Navigate to the experiments directory:
   ```bash
   cd ../my-mlflow-experiments
   ```
2. Train the models and log them to MLflow:
   ```bash
   python train_models.py
   ```
3. Evaluate the runs, select the winner, and transition it to the "Staging" registry:
   ```bash
   python select_model.py
   ```
4. View the MLflow UI to compare runs:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```
   *Access the UI at http://localhost:5000*

---

## Phase 3: Model Serving (FastAPI)
Serve the winning model via a REST API.

1. Navigate to the API directory:
   ```bash
   cd ../my-fraud-api
   ```
2. Start the FastAPI server using Uvicorn:
   ```bash
   uvicorn app:app --reload
   ```
   *The server runs at http://localhost:8000*

3. **Available Endpoints:**
   * `GET /health` - API health check
   * `GET /model-info` - Model metadata and expected features
   * `POST /predict` - Single transaction prediction
   * `POST /predict/batch` - Batch transaction predictions
   * `GET /metrics` - Usage metrics (latency, total calls, fraud %)

4. **Testing the API:**
   In a separate terminal window, run the test script to send 5 mock transactions to the API:
   ```bash
   python test_api.py
   ```
   Alternatively, view the interactive Swagger UI documentation at [http://localhost:8000/docs](http://localhost:8000/docs).