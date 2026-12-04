
let chart;

const $ = id => document.getElementById(id);
const round = (v, n = 0) => Number(v).toFixed(n);

function emoji(code) {
    if (code === 0) return "☀️";
    if ([1, 2].includes(code)) return "🌤️";
    if (code === 3) return "☁️";
    if ([45, 48].includes(code)) return "🌫️";
    if ([51, 53, 55, 61, 63, 65, 80, 81, 82].includes(code)) return "🌧️";
    if ([71, 73, 75, 77, 85, 86].includes(code)) return "❄️";
    if ([95, 96, 99].includes(code)) return "⛈️";
    return "🌡️";
}

function dayName(s) {
    return new Date(s + "T12:00:00").toLocaleDateString("ru-RU", {
        weekday: "short",
        day: "numeric",
        month: "short"
    });
}

async function getJSON(url) {
    const r = await fetch(url);
    const j = await r.json();

    if (!r.ok || j.ok === false) {
        throw new Error(j.error || "Ошибка сервера");
    }

    return j;
}

async function loadWeather() {
    const d = await getJSON("/api/weather");
    const c = d.current;
    const day = d.daily;

    $("temperature").textContent = `${round(c.temperature_2m)}°`;
    $("description").textContent = c.description;
    $("feelsLike").textContent = round(c.apparent_temperature);
    $("feelsStat").textContent = `${round(c.apparent_temperature)}°C`;

    $("humidity").textContent = `${c.relative_humidity_2m}%`;

    // API возвращает км/ч, переводим в м/с
    $("wind").textContent = `${round(c.wind_speed_10m / 3.6, 1)} м/с`;

    $("pressure").textContent = `${round(c.pressure_msl)} гПа`;
    $("clouds").textContent = `${c.cloud_cover}%`;
    $("precipitation").textContent = `${round(c.precipitation, 1)} мм`;

    $("weatherIcon").textContent = emoji(c.weather_code);
    $("updated").textContent = c.time.replace("T", " ");

    $("forecast").innerHTML = day.time.map((date, i) => `
        <div class="day">
            <div class="date">${dayName(date)}</div>
            <div class="emoji">${emoji(day.weather_code[i])}</div>
            <b>${round(day.temperature_2m_max[i])}° / ${round(day.temperature_2m_min[i])}°</b>
            <small>Осадки: ${day.precipitation_probability_max[i] ?? 0}%</small>
        </div>
    `).join("");

    const labels = d.hourly.time.slice(0, 48).map(x => x.slice(11, 16));
    const temps = d.hourly.temperature_2m.slice(0, 48);

    if (chart) chart.destroy();

    if (window.Chart && $("tempChart")) {
        chart = new Chart($("tempChart"), {
            type: "line",
            data: {
                labels,
                datasets: [{
                    label: "Температура, °C",
                    data: temps,
                    borderColor: "#78b7ff",
                    backgroundColor: "#78b7ff22",
                    fill: true,
                    tension: 0.32,
                    pointRadius: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false
            }
        });
    }
}

async function loadModel() {
    const d = await getJSON("/api/model");

    if (!d.trained) {
        $("modelStatus").textContent = "Не обучена";
        $("prediction").textContent = "—";
        $("modelInfo").textContent = d.status;
        $("contributions").textContent = "Модель пока не обучена.";
        return;
    }

    $("modelStatus").textContent = "Модель активна";
    $("prediction").textContent = `${round(d.prediction_24h, 2)}°C`;

    $("modelInfo").textContent =
        `${d.model.version} · обучена: ${d.model.trained_at}`;

    $("mae").textContent = `${round(d.model.mae, 2)}°C`;
    $("rmse").textContent = `${round(d.model.rmse, 2)}°C`;
    $("samples").textContent = d.model.samples;

    const names = {
        temperature: "Температура",
        humidity: "Влажность",
        pressure: "Давление",
        wind: "Ветер",
        clouds: "Облачность",
        hour_sin: "Синус часа",
        hour_cos: "Косинус часа",
        year_sin: "Синус дня года",
        year_cos: "Косинус дня года"
    };

    $("contributions").innerHTML =
        Object.entries(d.contributions).map(([k, v]) => `
            <div class="contribution">
                <span>${names[k] || k}</span>
                <b>${v.contribution >= 0 ? "+" : ""}${round(v.contribution, 3)}°C</b>
            </div>
        `).join("");
}

async function loadComparison() {
    $("comparison").textContent = "Выполняется сравнение…";

    try {
        const d = await getJSON("/api/compare");

        if (!d.trained) {
            $("comparison").textContent = d.status;
            return;
        }

        $("comparison").innerHTML = `
            <div class="compare-values">
                <div><span>Наша модель</span><b>${round(d.model_prediction, 2)}°C</b></div>
                <div><span>Open-Meteo</span><b>${round(d.open_meteo, 2)}°C</b></div>
                <div><span>Разница</span><b>${round(d.difference, 2)}°C</b></div>
            </div>
            <p>Сравнение на ${d.target_time.replace("T", " ")}.</p>
        `;
    } catch (e) {
        $("comparison").textContent = e.message;
    }
}

async function loadAll() {
    try {
        await loadWeather();
    } catch (e) {
        $("description").textContent = "Ошибка загрузки погоды: " + e.message;
    }

    try {
        await loadModel();
    } catch (e) {
        $("modelInfo").textContent = "Ошибка модели: " + e.message;
    }
}

$("refreshBtn")?.addEventListener("click", loadAll);
$("compareBtn")?.addEventListener("click", loadComparison);

loadAll();
