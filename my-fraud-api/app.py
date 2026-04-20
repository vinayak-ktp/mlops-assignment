import numpy as np
import time
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd

app = FastAPI()

_prediction_count = 0
_fraud_count = 0
_latencies = []

np.random.seed(42)
n = 2000
X = pd.DataFrame({
    "amount": np.random.normal(150, 80, n),
    "num_transactions_24h": np.random.randint(1, 15, n),
    "distance_from_home_km": np.random.exponential(30, n),
    "is_weekend": np.random.randint(0, 2, n),
})
y = ((X["amount"] > 300) & (X["num_transactions_24h"] > 8)).astype(int)
y |= (np.random.rand(n) < 0.03).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

FEATURES = ["amount", "num_transactions_24h", "distance_from_home_km", "is_weekend"]


class Transaction(BaseModel):
    amount: float
    num_transactions_24h: int
    distance_from_home_km: float
    is_weekend: int


def risk_level(prob: float) -> str:
    if prob < 0.4:
        return "LOW"
    elif prob < 0.7:
        return "MEDIUM"
    return "HIGH"


def predict_single(txn: Transaction):
    row = [[txn.amount, txn.num_transactions_24h, txn.distance_from_home_km, txn.is_weekend]]
    prob = float(model.predict_proba(row)[0][1])
    return {"fraud_probability": round(prob, 4), "is_fraud": prob >= 0.5, "risk_level": risk_level(prob)}


@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForest"}


@app.get("/model-info")
def model_info():
    return {"model_type": "RandomForestClassifier", "version": "1.0.0", "features": FEATURES}


@app.post("/predict")
def predict(txn: Transaction):
    global _prediction_count, _fraud_count, _latencies
    start = time.time()
    result = predict_single(txn)
    _latencies.append(time.time() - start)
    _prediction_count += 1
    if result["is_fraud"]:
        _fraud_count += 1
    return result


@app.post("/predict/batch")
def predict_batch(txns: List[Transaction]):
    global _prediction_count, _fraud_count, _latencies
    results = []
    for txn in txns:
        start = time.time()
        result = predict_single(txn)
        _latencies.append(time.time() - start)
        _prediction_count += 1
        if result["is_fraud"]:
            _fraud_count += 1
        results.append(result)
    return results


@app.get("/metrics")
def metrics():
    avg_latency = sum(_latencies) / len(_latencies) if _latencies else 0.0
    fraud_pct = (_fraud_count / _prediction_count * 100) if _prediction_count else 0.0
    return {
        "total_predictions": _prediction_count,
        "avg_latency_ms": round(avg_latency * 1000, 3),
        "fraud_percentage": round(fraud_pct, 2),
    }
