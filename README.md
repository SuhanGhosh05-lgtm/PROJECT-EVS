# KLIMA — EVS Climate AI

A full-stack **Environmental Studies (EVS)** climate, weather, and air quality intelligence platform built with a **FastAPI** backend, **scikit-learn** models with automatic in-memory fallbacks, live external APIs (**WAQI** and **AccuWeather**), and an interactive 3D globe/map web dashboard.

🌐 **Live Website:** [https://klima-evs.onrender.com](https://klima-evs.onrender.com)

---

## Live Deployment & Endpoints

* **Live Dashboard & API:** [https://klima-evs.onrender.com](https://klima-evs.onrender.com)
* **Health Check:** [https://klima-evs.onrender.com/health](https://klima-evs.onrender.com/health)
* **Dashboard Summary (Kolkata):** [https://klima-evs.onrender.com/dashboard-summary?location=Kolkata](https://klima-evs.onrender.com/dashboard-summary?location=Kolkata)

> **Note:** Hosted on Render's free tier, the instance may spin down after periods of inactivity and take up to ~1 minute to wake on the first request.

---

## Highlights & Capabilities

* **Unified Dashboard Endpoint (`/dashboard-summary`):** Aggregates weather, air quality, climate, satellite, and WRF outputs in parallel with per-task fallback protection.
* **Smart Air Quality Resolution:** Fetches live station readings from **WAQI**, filters out distant stations, and falls back to **Open-Meteo CAMS** when a local station is unavailable or too far away.
* **Resilient Machine Learning Pipeline:** Loads trained `scikit-learn` models via `joblib` (`rainfall_ml_model.pkl`, `aqi_timeseries_model.pkl`, `disaster_rf_model.pkl`, `wrf_rf_model.pkl`) and automatically constructs compatible in-memory `RandomForest` fallbacks if any artifact is missing or mismatched.
* **Interactive Frontend:** Features a 3D globe/map view, quick-select city hubs (Kolkata, Mumbai, New Delhi, Japan, Iceland), atmosphere/weather presets, coordinate lookup, and live API latency telemetry.

---

## Repository Structure

| File / Folder | Purpose |
| :--- | :--- |
| `main.py` | FastAPI application, endpoints (`/`, `/health`, `/dashboard-summary`), external API clients, and ML model loader/fallbacks |
| `requirements.txt` | Python runtime dependencies (`fastapi`, `uvicorn`, `requests`, `urllib3`, `python-dotenv`, `joblib`, `numpy`, `pandas`, `scikit-learn`) |
| `models/` | Serialized `.pkl` model artifacts loaded at startup when present |
| `train_*.py` | Model training scripts (rainfall, AQI time-series, climate, disaster, and WRF models) |
| `test_*.py` / `validate_*.py` | Data download, testing, and model validation scripts |

---

## Environment Variables

Configure these variables locally in a `.env` file (keep `.env` out of Git) and in your cloud hosting dashboard:

| Variable | Required | Description |
| :--- | :--- | :--- |
| `WAQI_API_TOKEN` | Recommended | API token for World Air Quality Index station queries |
| `ACCUWEATHER_API_KEY` | Recommended | API key for AccuWeather weather and forecast lookups |

---

## Local Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
