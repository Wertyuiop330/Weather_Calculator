import csv
import json
import math
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import requests
from flask import Flask, jsonify, render_template

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model_parameters.csv"
CITY = os.environ.get("WEATHER_CITY", "Shamalgan")
COUNTRY = os.environ.get("WEATHER_COUNTRY", "Kazakhstan")
TIMEZONE = "Asia/Almaty"
API_TIMEOUT = 20

app = Flask(__name__)

FEATURES = [
    "temperature", "humidity", "pressure", "wind", "clouds",
    "hour_sin", "hour_cos", "year_sin", "year_cos"
]

@lru_cache(maxsize=8)
def geocode_city(city, country):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    response = requests.get(
        url, params={"name": city, "count": 10, "language": "ru", "format": "json"},
        timeout=API_TIMEOUT
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    if not results:
        raise RuntimeError(f"Не удалось найти населённый пункт: {city}")
    # Prefer Kazakhstan match, then the first result.
    chosen = next((x for x in results if country.lower() in
                   (x.get("country", "").lower())), results[0])
    return {
        "latitude": chosen["latitude"],
        "longitude": chosen["longitude"],
        "name": chosen.get("name", city),
        "admin1": chosen.get("admin1", ""),
        "country": chosen.get("country", country),
    }

def fetch_weather():
    place = geocode_city(CITY, COUNTRY)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "timezone": TIMEZONE,
        "forecast_days": 7,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,weather_code,cloud_cover,pressure_msl,wind_speed_10m"
        ),
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation_probability,"
            "precipitation,weather_code,cloud_cover,pressure_msl,wind_speed_10m"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,precipitation_sum,"
            "sunrise,sunset,wind_speed_10m_max"
        ),
    }
    response = requests.get(url, params=params, timeout=API_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    payload["place"] = place
    return payload

def weather_label(code):
    labels = {
        0: "Ясно", 1: "Преимущественно ясно", 2: "Переменная облачность",
        3: "Пасмурно", 45: "Туман", 48: "Изморозь",
        51: "Лёгкая морось", 53: "Морось", 55: "Сильная морось",
        61: "Небольшой дождь", 63: "Дождь", 65: "Сильный дождь",
        71: "Небольшой снег", 73: "Снег", 75: "Сильный снег",
        80: "Ливень", 81: "Сильный ливень", 82: "Очень сильный ливень",
        95: "Гроза", 96: "Гроза с градом", 99: "Сильная гроза с градом"
    }
    return labels.get(code, "Погодные условия")

def load_model():
    if not MODEL_FILE.exists():
        return None, "Файл model_parameters.csv не найден"
    try:
        with MODEL_FILE.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "feature" not in rows[0] or "coefficient" not in rows[0]:
            return None, "Формат файла параметров не распознан. Обучите модель скриптом model/train_model.py."
        params = {}
        for row in rows:
            name = (row.get("feature") or "").strip()
            if name in FEATURES:
                params[name] = {
                    "coefficient": float(row["coefficient"]),
                    "mean": float(row.get("mean") or 0),
                    "std": max(float(row.get("std") or 1), 1e-9),
                }
        if not all(k in params for k in FEATURES):
            return None, "В файле не хватает параметров. Обучите модель на исторических CSV."
        first = rows[0]
        intercept = float(first.get("intercept") or 0)
        return {
            "params": params,
            "intercept": intercept,
            "mae": float(first.get("mae") or 0),
            "rmse": float(first.get("rmse") or 0),
            "samples": int(float(first.get("samples") or 0)),
            "trained_at": first.get("trained_at") or "не указано",
            "version": first.get("version") or "Weather Calculator ML",
        }, "Модель загружена"
    except Exception as exc:
        return None, f"Ошибка чтения параметров: {exc}"

def make_features(current, timestamp):
    dt = datetime.fromisoformat(timestamp)
    hour_angle = 2 * math.pi * dt.hour / 24
    day_angle = 2 * math.pi * dt.timetuple().tm_yday / 365.25
    return {
        "temperature": float(current["temperature_2m"]),
        "humidity": float(current["relative_humidity_2m"]),
        "pressure": float(current["pressure_msl"]),
        "wind": float(current["wind_speed_10m"]),
        "clouds": float(current["cloud_cover"]),
        "hour_sin": math.sin(hour_angle),
        "hour_cos": math.cos(hour_angle),
        "year_sin": math.sin(day_angle),
        "year_cos": math.cos(day_angle),
    }

def predict(model, current, timestamp):
    features = make_features(current, timestamp)
    contributions = {}
    result = model["intercept"]
    for name in FEATURES:
        p = model["params"][name]
        normalized = (features[name] - p["mean"]) / p["std"]
        contribution = normalized * p["coefficient"]
        contributions[name] = {
            "value": features[name],
            "normalized": normalized,
            "coefficient": p["coefficient"],
            "contribution": contribution,
        }
        result += contribution
    return result, contributions

@app.route("/")
@app.route("/")
@app.route("/")
def home():
    return render_template("index.html", city=CITY)
    <h1>WEATHER CALCULATOR</h1>
    <h2>Shamalgan</h2>
    <h3>Демонстрационные данные</h3>
    <p>Температура: +3 °C</p>
    <p>Ощущается как: 0 °C</p>
    <p>Влажность: 69%</p>
    <p>Давление: 1013 hPa</p>
    <p>Ветер: 1 м/с</p>
    <p>Облачность: 58%</p>
    """

@app.route("/api/weather")
def api_weather():
    try:
        data = fetch_weather()
        current = data["current"]
        daily = data["daily"]
        hourly = data["hourly"]
        current["description"] = weather_label(current.get("weather_code", -1))
        return jsonify({
            "ok": True,
            "place": data["place"],
            "current": current,
            "daily": daily,
            "hourly": hourly,
            "updated": current.get("time"),
            "units": data.get("current_units", {}),
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

@app.route("/api/model")
def api_model():
    try:
        data = fetch_weather()
        model, status = load_model()
        if not model:
            return jsonify({
                "ok": True, "trained": False, "status": status,
                "place": data["place"], "current": data["current"]
            })
        prediction, contributions = predict(
            model, data["current"], data["current"]["time"]
        )
        return jsonify({
            "ok": True, "trained": True, "status": status,
            "prediction_24h": round(prediction, 2),
            "model": {k: model[k] for k in
                      ("version", "mae", "rmse", "samples", "trained_at")},
            "contributions": contributions,
            "place": data["place"],
            "current": data["current"],
            "forecast_time": data["current"]["time"],
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

@app.route("/api/compare")
def api_compare():
    try:
        data = fetch_weather()
        model, status = load_model()
        if not model:
            return jsonify({"ok": True, "trained": False, "status": status})
        hourly = data["hourly"]
        times = hourly["time"]
        current_time = data["current"]["time"]
        try:
            index = times.index(current_time)
        except ValueError:
            index = min(range(len(times)), key=lambda i: abs(
                datetime.fromisoformat(times[i]) -
                datetime.fromisoformat(current_time)
            ))
        target_index = min(index + 24, len(times) - 1)
        target_time = times[target_index]
        predicted, _ = predict(model, data["current"], current_time)
        actual = hourly["temperature_2m"][target_index]
        return jsonify({
            "ok": True, "trained": True,
            "model_prediction": round(predicted, 2),
            "open_meteo": round(float(actual), 2),
            "difference": round(predicted - float(actual), 2),
            "target_time": target_time,
            "model_mae": model["mae"],
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

@app.route("/health")
def health():
    return jsonify({"status": "ok", "app": "Weather_Calculator"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
