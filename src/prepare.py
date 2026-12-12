from pathlib import Path
import hashlib

import numpy as np
import yaml
from PIL import Image, ImageOps


# Загрузка параметров
with open("params.yaml", encoding="utf-8") as file:
    params = yaml.safe_load(file)

image_size = params["prepare"]["image_size"]

input_dir = Path("data/raw")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

# Числовые метки классов
classes = {
    "non_food": 0,
    "food": 1
}

seen = set()

# Сохраняем приоритет тестовой выборки
for split in ["evaluation", "validation", "training"]:

    X = []
    y = []

    for class_name, label in classes.items():

        folder = input_dir / split / class_name

        for path in sorted(folder.glob("*.jpg")):

            # Проверка дубликатов
            file_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if file_hash in seen:
                continue

            try:
                with Image.open(path) as image:

                    image = ImageOps.exif_transpose(image)

                    # Преобразование в RGB
                    image = image.convert("RGB")

                    # Изменение размера
                    image = image.resize(
                        (image_size, image_size),
                        Image.Resampling.LANCZOS
                    )

                    # Нормализация
                    array = np.asarray(
                        image,
                        dtype=np.float32
                    ) / 255.0

                    X.append(array)
                    y.append(label)

                    seen.add(file_hash)

            except (OSError, ValueError):
                print(f"Поврежденное изображение: {path}")

    # Преобразование списков в массивы
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    if len(X) == 0:
        raise ValueError(f"Пустая выборка: {split}")

    # Сохранение подготовленных данных
    np.savez_compressed(
        output_dir / f"{split}.npz",
        X=X,
        y=y
    )

    print(f"\nВыборка: {split}")
    print(f"Размерность X: {X.shape}")
    print(f"Размерность y: {y.shape}")
    print(f"Еда: {np.sum(y == 1)}")
    print(f"Не еда: {np.sum(y == 0)}")

print("\nПредобработка завершена")
