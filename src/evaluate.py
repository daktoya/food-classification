from pathlib import Path
import json

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Загрузка обученной модели
model = joblib.load("models/model.joblib")


# Загрузка валидационной выборки
with np.load("data/processed/validation.npz") as data:
    X = data["X"]
    y = data["y"]


# Преобразование изображений в векторы
X = X.reshape(len(X), -1)


# Получение предсказаний
predictions = model.predict(X)


# Расчет метрик
metrics = {
    "accuracy": float(accuracy_score(y, predictions)),
    "precision": float(precision_score(
        y, predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y, predictions, zero_division=0
    )),
    "f1": float(f1_score(
        y, predictions, zero_division=0
    ))
}


# Сохранение результатов
Path("metrics").mkdir(exist_ok=True)

with open("metrics/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)


# Вывод результатов
print("\nРезультаты оценки модели:")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")
