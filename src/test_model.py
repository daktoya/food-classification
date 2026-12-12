import numpy as np
import joblib
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

model = joblib.load("models/model.joblib")

with np.load("data/processed/evaluation.npz") as data:
    X = data["X"]
    y = data["y"]

X = X.reshape(len(X), -1)

predictions = model.predict(X)

metrics = {
    "accuracy": float(accuracy_score(y, predictions)),
    "precision": float(precision_score(y, predictions)),
    "recall": float(recall_score(y, predictions)),
    "f1": float(f1_score(y, predictions)),
    "confusion_matrix": confusion_matrix(
        y, predictions
    ).tolist()
}

with open("metrics/test_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Модель:", type(model).__name__)
print("Количество изображений:", len(X))
print(json.dumps(metrics, indent=4))
