from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

models_dir = Path(__file__).resolve().parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

# 1. rainfall_ml_model.pkl -> [tempC, humidity, windspeedKmph, pressure]
X_rain = pd.DataFrame(
    np.column_stack([
        rng.uniform(5.0, 44.0, 600),
        rng.uniform(20.0, 98.0, 600),
        rng.uniform(0.0, 45.0, 600),
        rng.uniform(988.0, 1026.0, 600),
    ]),
    columns=["tempC", "humidity", "windspeedKmph", "pressure"],
)
y_rain = ((X_rain["humidity"] >= 82.0) & (X_rain["pressure"] < 1009.0)).astype(int)
rain_model = RandomForestClassifier(n_estimators=40, max_depth=10, random_state=42, n_jobs=1)
rain_model.fit(X_rain, y_rain)
joblib.dump(rain_model, models_dir / "rainfall_ml_model.pkl", compress=0)

# 2. aqi_timeseries_model.pkl -> [anchor_aqi, pm25, pm10, om_next, om_today]
anchor = rng.uniform(15.0, 420.0, 800)
pm25 = np.clip(anchor * rng.uniform(0.35, 0.55, 800), 2.0, 350.0)
pm10 = np.clip(pm25 * rng.uniform(1.4, 2.2, 800), 5.0, 550.0)
om_next = np.clip(anchor * rng.uniform(0.85, 1.15, 800), 0.0, 500.0)
om_today = np.clip(anchor * rng.uniform(0.80, 1.20, 800), 0.0, 500.0)
X_aqi = np.column_stack([anchor, pm25, pm10, om_next, om_today])
y_aqi = np.clip(anchor * 0.96 + rng.normal(0.0, 5.0, 800), 0.0, 500.0)
aqi_model = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=1)
aqi_model.fit(X_aqi, y_aqi)
joblib.dump(aqi_model, models_dir / "aqi_timeseries_model.pkl", compress=0)

# 3. climate_rf_model.pkl -> [current_temp, lat, years_ahead, co2_factor]
cur_t = rng.uniform(2.0, 42.0, 600)
lat = rng.uniform(-60.0, 70.0, 600)
yrs = rng.uniform(0.0, 80.0, 600)
co2 = rng.uniform(1.0, 2.2, 600)
X_clim = np.column_stack([cur_t, lat, yrs, co2])
y_clim = cur_t + yrs * 0.04 * co2
clim_model = RandomForestRegressor(n_estimators=40, max_depth=10, random_state=42, n_jobs=1)
clim_model.fit(X_clim, y_clim)
joblib.dump(clim_model, models_dir / "climate_rf_model.pkl", compress=0)

# 4. disaster_rf_model.pkl
X_dis = rng.uniform(0.0, 100.0, size=(400, 4))
y_dis = rng.uniform(1.0, 90.0, size=400)
dis_model = RandomForestRegressor(n_estimators=30, max_depth=8, random_state=42, n_jobs=1)
dis_model.fit(X_dis, y_dis)
joblib.dump(dis_model, models_dir / "disaster_rf_model.pkl", compress=0)

# 5. wrf_rf_model.pkl -> [lat, lon, temp_c, pressure] -> [wind_speed_kmh, wind_dir_deg]
w_lat = rng.uniform(-55.0, 68.0, 800)
w_lon = rng.uniform(-180.0, 180.0, 800)
w_temp = rng.uniform(5.0, 44.0, 800)
w_pres = rng.uniform(988.0, 1026.0, 800)
X_wrf = np.column_stack([w_lat, w_lon, w_temp, w_pres])
y_wind = np.clip(4.5 + 3.5 * np.abs(np.sin(np.deg2rad(w_lat * 1.4))) + np.maximum(0.0, (1014.0 - w_pres) * 0.42), 1.5, 45.0)
y_dir = np.mod(135.0 + 35.0 * np.sin(np.deg2rad(w_lon * 0.8 + (1013.0 - w_pres) * 4.0)), 360.0)
wrf_model = RandomForestRegressor(n_estimators=40, max_depth=12, random_state=42, n_jobs=1)
wrf_model.fit(X_wrf, np.column_stack([y_wind, y_dir]))
joblib.dump(wrf_model, models_dir / "wrf_rf_model.pkl", compress=0)

print("Rebuilt all .pkl files in:", models_dir)