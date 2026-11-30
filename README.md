# KLIMA — EVS Climate AI

A full-stack Environmental Studies (EVS) climate, weather, and air quality intelligence dashboard powered by a **FastAPI** backend, **scikit-learn** models with automatic in-memory fallbacks, live external API integrations (**WAQI** and **AccuWeather**), and an interactive web dashboard.

## Live Deployment

* **Live App & API:** `https://klima-evs.onrender.com`
* **Health Check:** `https://klima-evs.onrender.com/health`
* **Dashboard Summary Endpoint:** `https://klima-evs.onrender.com/dashboard-summary?location=Kolkata`

## Key Features

* **Dashboard Aggregation (`/dashboard-summary`):** Combines weather, air quality, climate, satellite, and WRF outputs with graceful fallback handling if an upstream source is slow or unavailable.
* **Air Quality & Weather Intelligence:** Queries WAQI station readings (with distance validation and Open-Meteo CAMS fallback when needed) and AccuWeather data.
* **ML Models & Fallbacks:** Loads trained `scikit-learn` models (`rainfall_ml_model.pkl`, `aqi_timeseries_model.pkl`, `disaster_rf_model.pkl`, `wrf_rf_model.pkl`) via `joblib`, automatically building in-memory `RandomForest` fallbacks if a model file is absent or incompatible.
* **Interactive Frontend:** Includes a 3D globe/map view, quick city hubs, atmosphere/weather modes, and live API latency status.

## Environment Variables

Set these in a local `.env` file (do not commit secrets) and in your hosting platform's environment settings:

* `WAQI_API_TOKEN` — Token for World Air Quality Index station lookups
* `ACCUWEATHER_API_KEY` — API key for AccuWeather forecast and weather data

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
