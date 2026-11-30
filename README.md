🌍 Klima — EVS Climate AIReal-Time Atmospheric Telemetry, Machine Learning Forecasting & 3D Geospatial Intelligence🚀 Live Deployment: https://klima-evs.onrender.com🌟 About KlimaKlima is an Environmental Studies (EVS) & Artificial Intelligence web platform that pairs a concurrent FastAPI backend with an interactive Three.js 3D Earth and HTML5 Canvas interface. It brings together real-time meteorological telemetry, air quality monitoring, multi-decadal climate and pollutant projections (2026–2100), hazard radar, and boundary-layer atmospheric metrics in a single workspace.🧭 System Architecture & Data Flowflowchart LR
    subgraph Client["🌐 Frontend (index.html)"]
        Globe["Three.js 3D Earth & Pin Raycaster"]
        FX["HTML5 Weather & AQI Canvas FX"]
        UI["Dashboard & Calendar (2026–2100)"]
    end

    subgraph API["⚡ FastAPI Backend (main.py)"]
        Pool["ThreadPoolExecutor (5 Parallel Workers)"]
        WeatherSvc["Rainfall & 7-Day Outlook"]
        AqiSvc["WAQI + CAMS AQI Engine"]
        ClimSvc["Climate & Pollutant Trajectories"]
        SatSvc["Satellite & USGS Hazard Radar"]
        WrfSvc["WRF / NWP Boundary-Layer Model"]
        Models["Joblib / Pickle Models + RF Fallbacks"]
    end

    subgraph Sources["🛰️ Upstream Telemetry Feeds"]
        OM["Open-Meteo Weather & CAMS"]
        WAQI["WAQI Stations"]
        USGS["USGS Earthquake Feed"]
        Accu["AccuWeather (Optional)"]
    end

    Globe -->|Select City / Click Globe| UI
    UI <-->|JSON over HTTP| Pool
    FX --- UI

    Pool --> WeatherSvc
    Pool --> AqiSvc
    Pool --> ClimSvc
    Pool --> SatSvc
    Pool --> WrfSvc

    WeatherSvc <--> Models
    AqiSvc <--> Models
    ClimSvc <--> Models
    WrfSvc <--> Models

    WeatherSvc <--> OM
    WeatherSvc <--> Accu
    AqiSvc <--> WAQI
    AqiSvc <--> OM
    ClimSvc <--> OM
    SatSvc <--> OM
    SatSvc <--> USGS
    WrfSvc <--> OM
🧩 Core Modules & CapabilitiesModuleWhat It DeliversData & Model Strategy1. Rainfall, Sky & 7-Day OutlookCurrent conditions, feels like, humidity, wind, pressure, 6-hour slots, and a 7-day temperature & precipitation strip.Uses WMO codes, active precipitation, and precipitation_sum (mm) to keep light drizzle (< 1.5 mm) capped and heavy rain (>= 2.5 mm) properly gated.2. WAQI Air QualityLive AQI score, range band, particulate readout ($\text{PM}_{2.5}$, $\text{PM}_{10}$), visual health spectrum, and next-hour / today / tomorrow predictions.Queries WAQI with station-distance & city validation, falls back to Open-Meteo CAMS with CPCB sub-indices, and blends ML predictions when available.3. Climate Horizon (2026–2100)Interactive target-year projections (2026–2100) for surface temperature and multi-year trajectories for $\text{PM}_{2.5}$, $\text{PM}_{10}$, $\text{NO}$, $\text{NO}_2$, $\text{O}_3$, $\text{SO}_2$, $\text{CO}$, and $\text{CO}_2$.Supports SSP1-2.6, SSP2-4.5, and SSP5-8.5 scenario rates alongside trained model predictions or deterministic trend fallbacks.4. Satellite Disaster RadarFlood risk, wildfire thermal index, and nearby USGS earthquakes ($500\text{ km}$ radius) with embedded map layer switching (Satellite, Hybrid, Terrain) and custom hotspot pinning.Combines live Open-Meteo rainfall/pressure/temperature/wind telemetry with USGS GeoJSON earthquake queries.5. WRF Boundary-Layer ModelSurface and elevated wind speeds ($10\text{m}$, $80\text{m}$, $120\text{m}$), vertical wind shear, gusts, barometric pressure, $\text{CAPE}$, boundary-layer height, and a 12-hour progression.Pulls live NWP hourly boundary-layer variables and optionally incorporates a loaded wrf_rf_model.pkl estimator.6. Weather Forecasting CalendarDate picker across 2026–2100 with quick presets (Today, +30 Days, Jul Monsoon, 2050, 2100) and leap-safe historical reference clamping (Feb 29 $\rightarrow$ Feb 28).Routes near-term, historical, and long-horizon dates cleanly with automatic client-side harmonic + telemetry fallback when offline.🌧️ Precipitation Volume & 7-Day Card RulesTo prevent inflated rain percentages on dry or light-drizzle days, 7-day forecast cards follow volume-aware thresholds:Daily Precipitation (mm)Display BehaviorVisual / Condition Handling< 1.5 mm with mm > 0Capped light rain probability (up to 20%) + mm readoutTreated as light drizzle / trace moisture rather than heavy rain< 1.5 mm with mm == 00%Shown as dry / cloudy sky (Overcast & Dry / Scattered Clouds / clear)1.5 mm to < 2.5 mmModerate range (clamped 25–75%) + mm readoutShown as light/moderate rain without jumping to 90%+ heavy-rain badges>= 2.5 mm90%+ rain chance + mm readoutShown as heavy rain / storm (unless snow conditions apply)📂 Repository Structure.
├── main.py                  # FastAPI application, ML model loaders, and climate/AQI/WRF/calendar endpoints
├── index.html               # Three.js 3D Earth, HTML5 canvas weather FX, calendar UI, and dashboard client
├── components/
│   └── models/              # Optional trained .pkl model artifacts (falls back to in-memory RandomForest)
├── frontend/                # Optional static frontend folder mounted at /static when present
├── vercel.json              # Rewrite rules for hybrid/serverless deployments
└── README.md                # Project documentation
🚀 Quick Start1. Clone & Install Dependenciesgit clone https://github.com/ghoshargha94-ops/PROJECT-EVS.git
cd PROJECT-EVS
pip install fastapi uvicorn requests python-dotenv numpy pandas scikit-learn joblib urllib3
2. Configure Environment Variables (Optional)Create a .env file in the project root if you want to use optional API keys:WAQI_API_TOKEN=your_waqi_api_token
ACCUWEATHER_API_KEY=your_accuweather_api_key
Klima works out of the box using Open-Meteo, USGS, and built-in fallback models even if optional API keys are not set.3. Run the Serveruvicorn main:app --reload --host 127.0.0.1 --port 8000
Then visit:App & 3D Globe: http://127.0.0.1:8000/ (or live at https://klima-evs.onrender.com)Swagger API Docs: http://127.0.0.1:8000/docsHealth Endpoint: http://127.0.0.1:8000/health🔌 API EndpointsEndpointMethodPurposeParameters/healthGETService status & API key flags—/dashboard-summaryGETAggregated weather, AQI, 7-day strip, 2050 climate, radar & WRF payloadlocation/predict-rainfallGETLive weather, rainfall verdict, 6h slots & 7-day forecastlocation/predict-aqiGETLive WAQI / CAMS AQI, particulates & near-term predictionslocation/pollutant-projectionGETMulti-year historical & projected pollutant serieslocation, scenario, years_back, years_forward/forecast-climateGETTarget-year temperature & adaptation risk projectionlocation, target_year/get-satellite-mapGETFlood, wildfire & USGS seismic risk + satellite map URLlocation/wrf-model-dataGETBoundary-layer wind shear, gusts, pressure, $\text{CAPE}$ & 12h progressionlocation/calendar-forecastGETSpecific-date weather & AQI projectionmonth, day, year, location/debug-aqiGETSide-by-side WAQI & CAMS diagnostic outputlocation/accuweather-alertsGETAccuWeather MinuteCast & severe alert detailslocation☁️ DeploymentRender: Hosted live at https://klima-evs.onrender.com running uvicorn main:app --host 0.0.0.0 --port $PORT. Ensure index.html is in the repository root or frontend/index.html so / serves the frontend.Vercel: Uses vercel.json to route non-asset requests to /api/index.py or you can host the FastAPI backend separately and configure the backend URL in the client.🙏 Data Sources & LibrariesWeather, Historical & Air Quality: Open-Meteo & Copernicus CAMSAir Quality Stations: World Air Quality Index (WAQI) & CPCB breakpointsSeismic Catalog: USGS Earthquake Hazards ProgramSevere Weather & MinuteCast: AccuWeatherFrameworks & Graphics: FastAPI, scikit-learn, Three.js, and Tailwind CSS
