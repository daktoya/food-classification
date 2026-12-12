from pathlib import Path

import numpy as np
import yaml
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# Загрузка параметров
with open("params.yaml", encoding="utf-8") as file:
    params = yaml.safe_load(file)

model_name = params["train"]["model"]
random_state = params["train"]["random_state"]


# Загрузка обучающей выборки
with np.load("data/processed/training.npz") as data:
    X_train = data["X"]
    y_train = data["y"]


# Преобразование изображений в одномерные векторы
X_train = X_train.reshape(len(X_train), -1)


# Выбор модели
if model_name == "logistic_regression":

    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state
    )

elif model_name == "random_forest":

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1
    )

elif model_name == "svm":

    model = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )

else:
    raise ValueError(f"Неизвестная модель: {model_name}")


# Обучение
print(f"Модель: {model_name}")
print(f"Количество объектов: {len(X_train)}")
print(f"Количество признаков: {X_train.shape[1]}")

print("Начало обучения...")

model.fit(X_train, y_train)


# Сохранение модели
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/model.joblib")

print("Обучение завершено")
print("Модель сохранена")
