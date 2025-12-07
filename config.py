# config.py

DATA_DIR = "data"
EVGPS_CSV = f"{DATA_DIR}/jeju_evgps_synthetic.csv"
ATTRACTIONS_CSV = f"{DATA_DIR}/jeju_attractions_synthetic.csv"
WEATHER_CSV = f"{DATA_DIR}/jeju_weather_synthetic.csv"

MODELS_DIR = "models"
MODEL_PATH = f"{MODELS_DIR}/r2tour_model.pkl"

# Distance threshold (degrees) to consider a GPS point "visiting" an attraction
# This is crude but fine for synthetic data (~2 km-ish depending on lat)
VISIT_DISTANCE_THRESHOLD = 0.02

RANDOM_STATE = 42
