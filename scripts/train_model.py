
"""
Обучение простой линейной модели на почасовых CSV.
Поддерживаемые названия столбцов: time/timestamp/date,
temperature_2m/temperature/temp, relative_humidity_2m/humidity,
pressure_msl/pressure, wind_speed_10m/wind, cloud_cover/clouds.
Цель: температура через 24 часа после строки признаков.
"""
import csv, math, sys
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "weather_data"
OUT = ROOT / "model_parameters.csv"

ALIASES = {
    "time": ["time", "timestamp", "date", "datetime"],
    "temperature": ["temperature_2m", "temperature", "temp"],
    "humidity": ["relative_humidity_2m", "humidity"],
    "pressure": ["pressure_msl", "pressure"],
    "wind": ["wind_speed_10m", "wind"],
    "clouds": ["cloud_cover", "clouds"],
}

FEATURES = [
    "temperature", "humidity", "pressure", "wind", "clouds",
    "hour_sin", "hour_cos", "year_sin", "year_cos"
]


def pick(row, names):
    for name in names:
        if name in row and row[name] not in ("", None):
            return row[name]
    return None


def load_rows():
    records = []

    for path in sorted(DATA_DIR.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    t = datetime.fromisoformat(
                        pick(row, ALIASES["time"]).replace("Z", "+00:00")
                    )
                    vals = {
                        k: float(pick(row, a))
                        for k, a in ALIASES.items()
                        if k != "time"
                    }
                    if len(vals) == 5:
                        records.append((t, vals))
                except Exception:
                    continue

    records.sort(key=lambda x: x[0])
    unique = {r[0]: r[1] for r in records}
    return sorted(unique.items())


def features(t, v):
    ha = 2 * math.pi * t.hour / 24
    ya = 2 * math.pi * t.timetuple().tm_yday / 365.25

    return [
        v["temperature"], v["humidity"], v["pressure"],
        v["wind"], v["clouds"],
        math.sin(ha), math.cos(ha),
        math.sin(ya), math.cos(ya)
    ]


def main():
    rows = load_rows()
    by_time = {t: v for t, v in rows}

    X = []
    y = []

    for t, v in rows:
        target_t = t + timedelta(hours=24)
        target = by_time.get(target_t)

        if target is None:
            continue

        X.append(features(t, v))
        y.append(target["temperature"])

    if len(X) < 100:
        print(
            f"Недостаточно пар данных: {len(X)}. "
            "Нужно хотя бы 100, желательно несколько месяцев."
        )
        sys.exit(1)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    split = max(1, int(len(X) * 0.8))

    x_train, x_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    means = x_train.mean(axis=0)
    stds = x_train.std(axis=0)
    stds[stds < 1e-9] = 1

    z = (x_train - means) / stds
    design = np.column_stack([np.ones(len(z)), z])

    weights = np.linalg.lstsq(design, y_train, rcond=None)[0]

    pred = np.column_stack([
        np.ones(len(x_val)),
        (x_val - means) / stds
    ]) @ weights

    errors = pred - y_val

    mae = float(np.mean(np.abs(errors))) if len(errors) else 0.0
    rmse = float(np.sqrt(np.mean(errors**2))) if len(errors) else 0.0

    trained = datetime.now().astimezone().isoformat(timespec="seconds")

    with OUT.open("w", encoding="utf-8", newline="") as f:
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
                "coefficient": weights[i + 1],
                "mean": means[i],
                "std": stds[i],
                "intercept": weights[0],
                "mae": mae,
                "rmse": rmse,
                "samples": len(X),
                "trained_at": trained,
                "version": "Weather_Calculator 3.0"
            })

    print(
        f"Готово. Пар: {len(X)}, "
        f"обучение: {len(x_train)}, проверка: {len(x_val)}"
    )
    print(f"MAE={mae:.3f} °C, RMSE={rmse:.3f} °C")
    print(f"Параметры сохранены: {OUT}")


if __name__ == "__main__":
    main()
