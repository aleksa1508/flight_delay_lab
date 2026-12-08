from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------
# 1. Putanje i konstante (sve dolazi iz backend/config.py, da se menja na jednom mjestu)
# --------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import config as cfg  # Python traži config.py u folderima iz sys.path

TARGET = cfg.TARGET
FEATURES = cfg.FEATURES

TUNING_CSV = cfg.TUNING_PATH
COMPARISON_CSV = cfg.FINAL_COMPARISON_PATH
MODEL_META_JSON = cfg.MODELS_PATH

# naziv u aplikaciji -> (fajl modela, kljuc u model_meta.json)
MODEL_FILES = {
    experiment: {
        "Dummy": (f"dummy_classifier_{experiment}.joblib", "Dummy"),
        "Logistic Regression": (f"logistic_regression_{experiment}.joblib", "LogReg"),
        "Decision Tree": (f"decision_tree_{experiment}.joblib", "DecisionTree"),
        "Random Forest": (f"random_forest_{experiment}.joblib", "RandomForest"),
    }
    for experiment in cfg.EXPERIMENTS
}
MODEL_COLORS = {"Dummy": "#9CA3AF", "Logistic Regression": "#2563EB",
                "Decision Tree": "#F59E0B", "Random Forest": "#10B981"}
OUTCOME_COLORS = {"Na vreme": "#60A5FA", "Kasni": "#F97316"}
LABELS = {0: "Na vreme", 1: "Kasni"}
SPLIT_NAMES = {"train": "Trening", "val": "Validacija", "test": "Test"}
DAY_NAMES = {1: "Pon", 2: "Uto", 3: "Sre", 4: "Čet", 5: "Pet", 6: "Sub", 7: "Ned"}

# atribut -> (citljiv naziv, grupa)
FEATURE_INFO = {
    "month": ("Mesec", "Vreme"),
    "day_of_week": ("Dan u nedelji", "Vreme"),
    "is_weekend": ("Vikend", "Vreme"),
    "dep_hour": ("Sat polaska", "Vreme"),
    "arr_hour": ("Sat dolaska", "Vreme"),
    "scheduled_time": ("Planirano trajanje leta", "Let"),
    "distance": ("Udaljenost", "Let"),
    "airline_delay_rate": ("Stopa kašnjenja kompanije", "Kompanija / ruta / aerodromi"),
    "origin_delay_rate": ("Stopa kašnjenja polaznog aerodroma", "Kompanija / ruta / aerodromi"),
    "dest_delay_rate": ("Stopa kašnjenja odredišnog aerodroma", "Kompanija / ruta / aerodromi"),
    "route_delay_rate": ("Stopa kašnjenja rute", "Kompanija / ruta / aerodromi"),
    "origin_flights_hour": ("Gustina saobraćaja (letova/sat)", "Saobraćaj"),
    "tail_prev_arrival_delay": ("Kašnjenje dolaska prethodnog leta", "TAIL"),
    "tail_prev_departure_delay": ("Kašnjenje polaska prethodnog leta", "TAIL"),
    "tail_prev_was_delayed": ("Prethodni let je kasnio", "TAIL"),
    "tail_hours_since_arrival": ("Sati od dolaska prethodnog leta", "TAIL"),
}
GROUP_COLORS = {"Vreme": "#2563EB", "Let": "#8B5CF6", "Kompanija / ruta / aerodromi": "#10B981",
                "Saobraćaj": "#F59E0B", "TAIL": "#EC4899"}

COLUMN_DESCRIPTIONS = {
    "month": "Mesec leta (1-12)",
    "day_of_week": "Dan u nedelji (1 = ponedeljak ... 7 = nedelja)",
    "is_weekend": "1 ako je subota ili nedelja",
    "dep_hour": "Planirani sat polaska",
    "arr_hour": "Planirani sat dolaska",
    "scheduled_time": "Planirano trajanje leta (min)",
    "distance": "Udaljenost (milje)",
    "origin_flights_hour": "Broj planiranih polazaka sa istog aerodroma u istom satu",
    "airline_delay_rate": "Target encoding: istorijska stopa kašnjenja kompanije (naučena na treningu)",
    "origin_delay_rate": "Target encoding: stopa kašnjenja polaznog aerodroma",
    "dest_delay_rate": "Target encoding: stopa kašnjenja odredišnog aerodroma",
    "route_delay_rate": "Target encoding: stopa kašnjenja rute",
    "airline / origin / dest / route": "Tekstualne oznake aerodroma i avio-kompanija (za analize u aplikaciji, ne ulaze u model)",
    "tail_prev_arrival_delay": "Kašnjenje dolaska prethodnog završenog leta istog aviona",
    "tail_prev_departure_delay": "Kašnjenje polaska prethodnog završenog leta istog aviona",
    "tail_prev_was_delayed": "1 ako je prethodni let istog aviona kasnio najmanje 15 minuta",
    "tail_hours_since_arrival": "Sati od stvarnog dolaska prethodnog leta do planiranog polaska",
    TARGET: "Ciljna promenljiva: 1 ako je kašnjenje pri dolasku ≥ 15 min",
}


# --------------------------------------------------------------------------
# 2. Ucitavanje (sa kesiranjem; kes se osvjezava kad se fajl promijeni)
# --------------------------------------------------------------------------
def dataset_has_features(directory: Path, splits: tuple[str, ...]) -> bool:
    if not (directory / "meta.json").exists():
        return False
    meta = read_json(directory / "meta.json")
    if meta is None:
        return False
    known = set(meta.get("features", [])) | set(meta.get("tail_features", []))
    if not set(FEATURES).issubset(known):
        return False
    required = set(FEATURES + [TARGET])
    return all(
        (directory / f"{split}.parquet").exists()
        and required.issubset(pq.ParquetFile(directory / f"{split}.parquet").schema.names)
        for split in splits
    )


def data_dir() -> Path:
    """Konacni podaci ako imaju sve atribute; inace validni razvojni podaci."""
    if dataset_has_features(cfg.PROCESSED_FINAL, ("train", "test")):
        return cfg.PROCESSED_FINAL
    if dataset_has_features(cfg.PROCESSED_DEV, ("train", "val", "test")):
        return cfg.PROCESSED_DEV
    return cfg.PROCESSED_DEV


def need(path: Path, command: str):
    """Ako fajl ne postoji prikazi sta treba pokrenuti i zaustavi stranicu."""
    if not Path(path).exists():
        st.error(f"Nedostaje `{Path(path).name}`. Ova stranica čita gotove rezultate.")
        st.markdown("Pokreni u terminalu (iz korena projekta):")
        st.code(command, language="bash")
        st.stop()


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def read_csv(path) -> pd.DataFrame | None:
    path = Path(path)
    return _read_csv(str(path), _mtime(path)) if path.exists() else None


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path) -> dict | None:
    path = Path(path)
    return _read_json(str(path), _mtime(path)) if path.exists() else None


def data_meta() -> dict | None:
    directory = data_dir()
    splits = ("train", "test") if directory == cfg.PROCESSED_FINAL else ("train", "val", "test")
    return read_json(directory / "meta.json") if dataset_has_features(directory, splits) else None


def model_meta() -> dict | None:
    return read_json(MODEL_META_JSON)


@st.cache_resource(show_spinner="Učitavam model...")
def _load_model(path: str, mtime: float):
    return joblib.load(path)


def load_model(name: tuple[str, str]):
    """Ucitani joblib model (pipeline sa scalerom za logisticku regresiju) ili None."""
    experiment, model_name = name
    path = cfg.MODELS_DIR / MODEL_FILES[experiment][model_name][0]
    return _load_model(str(path), _mtime(path)) if path.exists() else None


def available_models(experiment: str) -> list:
    return [name for name, (filename, _) in MODEL_FILES[experiment].items() if (cfg.MODELS_DIR / filename).exists()]


def artifacts_status() -> dict:
    fin, dev = cfg.PROCESSED_FINAL, cfg.PROCESSED_DEV
    return {
        "Podaci – final (trening / test)": dataset_has_features(fin, ("train", "test")),
        "Podaci – dev (trening / validacija)": dataset_has_features(dev, ("train", "val", "test")),
        "Rezultati tuninga": TUNING_CSV.exists(),
        "Konačni modeli": all(
            len(available_models(experiment)) == len(MODEL_FILES[experiment])
            for experiment in MODEL_FILES
        ),
        "Poređenje algoritama": COMPARISON_CSV.exists(),
    }


@st.cache_data(show_spinner="Učitavam uzorak...")
def load_sample(path: str, columns: tuple | None = None, n: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """
    Nasumican uzorak iz parquet fajla. Cita se po jedna 'row group' (ne cijeli fajl odjednom),
    pa memorija ostaje mala i na milionima redova, a uzorak pokriva ceo skup.
    """
    pf = pq.ParquetFile(path)
    cols = list(columns) if columns else None
    per_group = max(1, n // pf.num_row_groups)
    parts = []
    for i in range(pf.num_row_groups):
        part = pf.read_row_group(i, columns=cols).to_pandas()
        parts.append(part.sample(min(per_group, len(part)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


@st.cache_data(show_spinner="Računam statistiku nad celim skupom...")
def delay_rate_by(column: str, split: str, base: str) -> pd.DataFrame:
    """Broj letova i udeo kasnjenja po vrijednostima jedne kolone (citaju se samo 2 kolone)."""
    df = pd.read_parquet(Path(base) / f"{split}.parquet", columns=[column, TARGET])
    g = df.groupby(column, observed=True)[TARGET].agg(["sum", "count"])
    out = g.reset_index().rename(columns={"sum": "kasni", "count": "letova"})
    out["udeo_kasnjenja"] = out["kasni"] / out["letova"]
    return out


@st.cache_resource(show_spinner="Učitavam trening i validacione podatke...")
def get_train_val():
    """
    Podaci za stranicu 'Treniranje'. Prvo razvojni skup (trening jan-avg / validacija sep),
    jer je on pripremljen bez curenja. Ako ga nema, podela po mjesecima iz konacnog treninga.
    Test skup se ovdje NIKAD ne koristi.
    """
    cols = FEATURES + [TARGET]
    dev, fin = cfg.PROCESSED_DEV, cfg.PROCESSED_FINAL
    if (dev / "train.parquet").exists() and (dev / "val.parquet").exists():
        if set(cols).issubset(pq.ParquetFile(dev / "train.parquet").schema.names) and set(cols).issubset(
            pq.ParquetFile(dev / "val.parquet").schema.names
        ):
            return (pd.read_parquet(dev / "train.parquet", columns=cols),
                    pd.read_parquet(dev / "val.parquet", columns=cols), "dev")
    if (fin / "train.parquet").exists():
        if not set(cols).issubset(pq.ParquetFile(fin / "train.parquet").schema.names):
            return None
        df = pd.read_parquet(fin / "train.parquet", columns=cols)
        return df[df["month"] <= cfg.DEV_TRAIN_LAST_MONTH], df[df["month"] == cfg.VAL_MONTH], "final"
    return None


@st.cache_data(show_spinner="Računam predikcije svih modela na test uzorku...")
def test_sample_scores(base: str, n: int, experiment: str, seed: int = 42):
    """Vjerovatnoce svih sacuvanih modela na istom nasumicnom uzorku test skupa."""
    features = cfg.EXPERIMENTS[experiment]
    sample = load_sample(str(Path(base) / "test.parquet"), tuple(features + [TARGET]), n, seed)
    X, y = sample[features], sample[TARGET].to_numpy()
    scores = {
        name: load_model((experiment, name)).predict_proba(X)[:, 1]
        for name in available_models(experiment)
    }
    return y, scores


# --------------------------------------------------------------------------
# 3. Metrike i treniranje na uzorku
# --------------------------------------------------------------------------
def best_f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    if len(thr) == 0:
        return 0.5
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[f1[:-1].argmax()])


def threshold_metrics(y, p, thr: float) -> dict:
    pred = p >= thr
    y = np.asarray(y).astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall, "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "flagged": (tp + fp) / len(y)}


def downsample(x, y, k: int = 400):
    """Smanjuje broj tacaka krive (grafik ostaje brz, oblik se ne mijenja)."""
    if len(x) <= k:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, k).astype(int))
    return np.asarray(x)[idx], np.asarray(y)[idx]


def build_model(name: str, params: dict):
    """Isti modeli i fiksni parametri kao u backend trening skriptama."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "Dummy":
        return make_pipeline(imputer, DummyClassifier(strategy="prior"))
    if name == "Logistic Regression":
        return make_pipeline(imputer, StandardScaler(), LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=cfg.RANDOM_STATE, **params))
    if name == "Decision Tree":
        return make_pipeline(imputer, DecisionTreeClassifier(
            class_weight="balanced", random_state=cfg.RANDOM_STATE, **params))
    if name == "Random Forest":
        return make_pipeline(imputer, RandomForestClassifier(
            n_jobs=-1, oob_score=True, class_weight="balanced", random_state=cfg.RANDOM_STATE, **params))
    raise ValueError(name)


def train_eval(name: str, params: dict, train: pd.DataFrame, val: pd.DataFrame,
               n_train: int, features: list[str] = FEATURES) -> dict:
    """Trenira na uzorku treninga, mjeri na validaciji. Vraca sve sto stranica treba za prikaz."""
    tr = train.sample(min(n_train, len(train)), random_state=cfg.RANDOM_STATE)
    X_tr, y_tr = tr[features], tr[TARGET].to_numpy()
    X_val, y_val = val[features], val[TARGET].to_numpy()

    model = build_model(name, params)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_sec = time.perf_counter() - t0

    p_tr = model.predict_proba(X_tr)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]
    pred_val = model.predict(X_val)
    thr = None if name == "Dummy" else best_f1_threshold(y_val, p_val)
    m = threshold_metrics(y_val, p_val, thr) if thr is not None else threshold_metrics(y_val, pred_val, 0.5)

    oob = None
    estimator = model[-1]
    if hasattr(estimator, "oob_decision_function_"):
        p_oob = estimator.oob_decision_function_[:, 1]
        ok = np.isfinite(p_oob)
        oob = float(roc_auc_score(y_tr[ok], p_oob[ok]))

    auc_tr, auc_val = roc_auc_score(y_tr, p_tr), roc_auc_score(y_val, p_val)
    summary = {
        "Algoritam": name,
        "Parametri": ", ".join(f"{k}={v}" for k, v in params.items()),
        "Trening redova": len(tr),
        "AUC trening": round(auc_tr, 4), "AUC validacija": round(auc_val, 4),
        "Razlika (overfitting)": round(auc_tr - auc_val, 4),
        "PR-AUC": round(average_precision_score(y_val, p_val), 4),
        "F1": round(m["f1"], 4), "Prag": None if thr is None else round(thr, 3),
        "Trajanje (s)": round(fit_sec, 1),
    }
    return {"summary": summary, "name": name, "params": params, "features": features, "y_tr": y_tr, "p_tr": p_tr,"pred_val": pred_val,
            "y_val": y_val, "p_val": p_val, "thr_best": thr, "oob": oob, "fit_sec": fit_sec, "auc_train": auc_tr, "auc_val": auc_val}

# --------------------------------------------------------------------------
# 4. Predikcija jednog leta
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Pripremam podatke za formu (jednom)...")
def prediction_lookups(base: str) -> dict:
    """Liste kompanija/aerodroma i tipicne vrijednosti (medijane) po ruti i po aerodromu/satu."""
    cols = ["airline", "origin", "dest", "distance", "scheduled_time", "dep_hour", "origin_flights_hour"]
    df = pd.read_parquet(Path(base) / "train.parquet", columns=cols)
    route = df.groupby(["origin", "dest"], observed=True)[["distance", "scheduled_time"]].median()
    flights = df.groupby(["origin", "dep_hour"], observed=True)["origin_flights_hour"].median()
    return {
        "airlines": sorted(df["airline"].astype(str).unique()),
        "origins": sorted(df["origin"].astype(str).unique()),
        "dests": sorted(df["dest"].astype(str).unique()),
        "route": {k: v for k, v in route.to_dict("index").items()},
        "flights": flights.to_dict(),
    }


def build_flight_row(meta: dict, features: list, *, airline, origin, dest, flight_date,
                     dep_time, arr_time, scheduled_time, distance, flights_hour, tail_values=None):
    """
    Pretvara unos iz forme u TACNO one atribute koje model ocekuje (isti redosljed).
    Stope kasnjenja dolaze iz target encoding mapa naucenih na treningu; nepoznata
    vrijednost dobija prosjecnu stopu (prior), isto kao u prepare_data.py.
    """
    te, prior = meta["target_encoding"], meta["prior"]
    route = f"{origin}_{dest}"
    dow = flight_date.weekday() + 1                      # 1 = ponedeljak ... 7 = nedelja
    rates = {
        "airline_delay_rate": te["airline"].get(airline, prior),
        "origin_delay_rate": te["origin"].get(origin, prior),
        "dest_delay_rate": te["dest"].get(dest, prior),
        "route_delay_rate": te["route"].get(route, prior),
    }
    tail_row = {feature: np.nan for feature in cfg.FEATURES_TAIL}
    if tail_values:
        tail_row.update(tail_values)
    row = {
        "month": flight_date.month, "day_of_week": dow, "is_weekend": int(dow in (6, 7)),
        "dep_hour": dep_time.hour, "arr_hour": arr_time.hour,
        "scheduled_time": float(scheduled_time), "distance": float(distance),
        "origin_flights_hour": int(flights_hour), **rates,
        **tail_row,
    }
    known = {"route": route in te["route"], "origin": origin in te["origin"], "dest": dest in te["dest"]}
    return pd.DataFrame([row])[features], rates, known


# --------------------------------------------------------------------------
# 5. UI pomocnici
# --------------------------------------------------------------------------
def apply_style():
    st.markdown("""
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1250px;}
      [data-testid="stMetricValue"] {font-size: 1.75rem;}
      [data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
      h1 {letter-spacing: -0.5px;}
    </style>""", unsafe_allow_html=True)


def page_header(title: str, subtitle: str | None = None):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def kpi(col, label: str, value, help: str | None = None, delta=None, delta_color: str = "normal"):
    """Kartica sa jednom metrikom u datoj koloni."""
    with col.container(border=True):
        st.metric(label, value, delta=delta, delta_color=delta_color, help=help)


def sidebar_status():
    with st.sidebar:
        st.divider()
        with st.expander("Status projekta"):
            for name, ok in artifacts_status().items():
                st.write(("✅ " if ok else "⬜ ") + name)
        st.caption("Aplikacija samo čita gotove rezultate. Trening na milionima redova radi se u `backend/` skriptama.")


def _stretch_kwargs(fn) -> dict:
    """Novi Streamlit sam siri elemente; stariji traze use_container_width=True."""
    params = inspect.signature(fn).parameters
    if "width" in params and getattr(params.get("use_container_width"), "default", False) is not False:
        return {}
    return {"use_container_width": True}


def show_plotly(fig, key: str | None = None):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, key=key, **_stretch_kwargs(st.plotly_chart))


def show_df(df, **kwargs):
    st.dataframe(df, hide_index=True, **_stretch_kwargs(st.dataframe), **kwargs)


def confusion_fig(tn: int, fp: int, fn: int, tp: int, title: str | None = None):
    """Matrica konfuzije: boja = udeo reda (Recall pogled), tekst = broj letova."""
    counts = np.array([[tn, fp], [fn, tp]])
    row_share = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
    text = [[f"{counts[i, j]:,}<br>({row_share[i, j]:.0%} reda)" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=row_share, x=["Predviđeno: na vreme", "Predviđeno: kasni"],
        y=["Stvarno: na vreme", "Stvarno: kasni"], text=text, texttemplate="%{text}",
        colorscale="Blues", showscale=False, zmin=0, zmax=1))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, height=330)
    return fig
