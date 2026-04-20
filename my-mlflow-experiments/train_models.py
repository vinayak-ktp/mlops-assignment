import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("my_fraud_models")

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

models = [
    ("LogisticRegression", LogisticRegression(C=0.1, max_iter=1000), {"C": 0.1}),
    ("LogisticRegression", LogisticRegression(C=10.0, max_iter=1000), {"C": 10.0}),
    ("RandomForest", RandomForestClassifier(n_estimators=50, random_state=42), {"n_estimators": 50}),
]

for model_name, model, params in models:
    with mlflow.start_run(run_name=f"{model_name}_C{params.get('C', params.get('n_estimators'))}"):
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        mlflow.log_params(params)
        mlflow.log_metrics({
            "auc_roc": roc_auc_score(y_test, proba),
            "auc_pr": average_precision_score(y_test, proba),
        })
        mlflow.sklearn.log_model(model, name="model", registered_model_name="my_fraud_detector")
