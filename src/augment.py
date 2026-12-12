from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageEnhance, ImageOps


# Загрузка параметров
with open("params.yaml", encoding="utf-8") as file:
    params = yaml.safe_load(file)["augment"]

rotation = params["rotation"]
brightness = params["brightness"]

rng = np.random.default_rng(params["random_state"])


# Загрузка исходной обучающей выборки
with np.load("data/processed/training.npz") as data:
    X = data["X"]
    y = data["y"]


print("Исходное количество изображений:", len(X))

augmented = []


# Создание дополнительных изображений
for array in X:

    # Преобразование массива в изображение
    image = Image.fromarray(
        np.rint(array * 255).astype(np.uint8)
    )

    # Горизонтальное отражение
    image = ImageOps.mirror(image)

    # Случайный поворот
    angle = rng.uniform(-rotation, rotation)

    image = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR
    )

    # Изменение яркости
    factor = rng.uniform(
        1 - brightness,
        1 + brightness
    )

    image = ImageEnhance.Brightness(image).enhance(factor)

    # Обратное преобразование в массив
    array = np.asarray(image, dtype=np.float32) / 255.0

    augmented.append(array)


# Объединение исходных и новых изображений
X_augmented = np.array(augmented, dtype=np.float32)

X_final = np.concatenate([X, X_augmented])
y_final = np.concatenate([y, y])


# Сохранение расширенного датасета
output_dir = Path("data/augmented")
output_dir.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output_dir / "training.npz",
    X=X_final,
    y=y_final
)


print("Создано новых изображений:", len(X_augmented))
print("Итоговое количество изображений:", len(X_final))
print("Размерность X:", X_final.shape)
print("Размерность y:", y_final.shape)
print("Еда:", np.sum(y_final == 1))
print("Не еда:", np.sum(y_final == 0))

print("Аугментация завершена")
