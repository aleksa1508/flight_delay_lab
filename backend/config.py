from pathlib import Path

# Putanje do fajlova - racunaju se od lokacije ovog fajla
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

AIRPORT_LOOKUP = DATA_DIR / "master.csv"        # BTS Master Coordinate table

PROCESSED_DEV = DATA_DIR / "processed_dev"      # direktorijum za cuvanje Parquet fajlova za DEV fazu
PROCESSED_FINAL = DATA_DIR / "processed_final"        # direktorijum za cuvanje Parquet fajlova za FINAL fazu

RESULTS_DIR = BASE_DIR / "results"
CONFIG_PATH = RESULTS_DIR / "feature_config.json"
TUNING_PATH = RESULTS_DIR / "feature_tuning.csv"
MODELS_DIR = BASE_DIR / "models"
FINAL_COMPARISON_PATH = RESULTS_DIR / "feature_comparison.csv"
MODELS_PATH = MODELS_DIR / "experiment_model_meta.json"

TARGET = "is_delayed"       # ciljna promenljiva: 1 = kasnjenje pri dolasku >= DELAY_THRESHOLD minuta
DELAY_THRESHOLD = 15
RANDOM_STATE = 42

# Vremenska podela po mesecima
DEV_TRAIN_LAST_MONTH = 8    # dev: trening 1-8 a validacija 9
VAL_MONTH = 9               # dev: validacija = septembar
FINAL_TRAIN_LAST_MONTH = 9  # final: trening 1-9 a  test 10-12

# Target encoding
TE_SMOOTHING = 50           # jacina kodiranja


# Atributi koje modeli koriste
FEATURES_BASE = [
    "month", "day_of_week", "is_weekend", "dep_hour", "arr_hour", "scheduled_time", "distance",
    "airline_delay_rate", "origin_delay_rate", "dest_delay_rate", "route_delay_rate",
    "origin_flights_hour",
]

FEATURES_TAIL = [
    "tail_prev_arrival_delay",
    "tail_prev_departure_delay",
    "tail_prev_was_delayed",
    "tail_hours_since_arrival",
]
FEATURES = FEATURES_BASE + FEATURES_TAIL

EXPERIMENTS = {
    "base": FEATURES_BASE,
    "base_tail": FEATURES,
}


# Konfiguracija modela
DT_BASE = dict(max_depth=12, min_samples_leaf=100)
RF_BASE = dict(n_estimators=100, max_depth=18, min_samples_leaf=100, max_features="sqrt")
INT_PARAMS = {"max_depth", "min_samples_leaf", "n_estimators"}
MODEL_PARAMS = {
    "Dummy": [],
    "LogReg": ["C"],
    "DecisionTree": ["max_depth", "min_samples_leaf"],
    "RandomForest": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
}