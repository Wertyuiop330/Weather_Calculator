
import csv
import math
import requests
import numpy as np

from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT = BASE_DIR / "model_parameters.csv"

LAT = 43.2389
LON = 76.8897
TIMEZONE = "Asia/Almaty"

FEATURES = [
    "temperature", "humidity", "pressure",
    "wind", "clouds", "hour_sin",
    "hour_cos", "year_sin", "year_cos"
]


def download_data():
    end = datetime.now(timezone.utc).date() - timedelta(days=7)
    start = end - timedelta(days=365)

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "pressure_msl,"
            "wind_speed_10m,"
            "cloud_cover"
        ),
        "timezone": TIMEZONE
    }

    print("Загрузка исторических данных...")

    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()

    data = response.json()["hourly"]

    print("Получено записей:", len(data["time"]))
    return data


def prepare_data(data):
    X = []
    y = []

    for i in range(len(data["time"]) - 24):
        try:
            timestamp = datetime.fromisoformat(data["time"][i])

            values = [
                data["temperature_2m"][i],
                data["relative_humidity_2m"][i],
                data["pressure_msl"][i],
                data["wind_speed_10m"][i],
                data["cloud_cover"][i]
            ]

            target = data["temperature_2m"][i + 24]

            if any(v is None for v in values) or target is None:
                continue

            hour = 2 * math.pi * timestamp.hour / 24
            day = 2 * math.pi * timestamp.timetuple().tm_yday / 365.25

            features = values + [
                math.sin(hour),
                math.cos(hour),
                math.sin(day),
                math.cos(day)
            ]

            X.append(features)
            y.append(float(target))

        except (ValueError, TypeError):
            continue

    return np.array(X, dtype=float), np.array(y, dtype=float)


def train():
    data = download_data()
    X, y = prepare_data(data)

    if len(X) < 200:
        raise RuntimeError("Недостаточно данных для обучения")

    split = int(len(X) * 0.8)

    X_train = X[:split]
    y_train = y[:split]

    X_test = X[split:]
    y_test = y[split:]

    means = X_train.mean(axis=0)
    stds = X_train.std(axis=0)
    stds[stds < 1e-9] = 1.0

    train_normalized = (X_train - means) / stds
    test_normalized = (X_test - means) / stds

    A = np.column_stack([
        np.ones(len(train_normalized)),
        train_normalized
    ])

    coefficients = np.linalg.lstsq(A, y_train, rcond=None)[0]

    test_predictions = (
        coefficients[0] +
        test_normalized @ coefficients[1:]
    )

    errors = test_predictions - y_test

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    print("Обучение завершено")
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("Обучающих примеров:", len(X_train))

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature", "coefficient", "mean", "std",
                "intercept", "mae", "rmse", "samples",
                "trained_at", "version"
            ]
        )

        writer.writeheader()

        for i, name in enumerate(FEATURES):
            writer.writerow({
                "feature": name,
                "coefficient": coefficients[i + 1],
                "mean": means[i],
                "std": stds[i],
                "intercept": coefficients[0] if i == 0 else "",
                "mae": mae if i == 0 else "",
                "rmse": rmse if i == 0 else "",
                "samples": len(X_train) if i == 0 else "",
                "trained_at": datetime.now().isoformat() if i == 0 else "",
                "version": "Weather Calculator ML 3.1" if i == 0 else ""
            })

    print("Файл создан:", OUTPUT)


if __name__ == "__main__":
    train()
