import json
import time

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as cfg


def build_model(name, params):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "Dummy":
        return make_pipeline(imputer, DummyClassifier(strategy="prior"))
    if name == "LogReg":
        return make_pipeline(
            imputer, StandardScaler(),
            LogisticRegression(**params, max_iter=1000, class_weight="balanced",
                               random_state=cfg.RANDOM_STATE),
        )
    if name == "DecisionTree":
        return make_pipeline(
            imputer,
            DecisionTreeClassifier(**params, class_weight="balanced", random_state=cfg.RANDOM_STATE),
        )
    return make_pipeline(
        imputer,
        RandomForestClassifier(**params, n_jobs=-1, class_weight="balanced",
                               oob_score=True, random_state=cfg.RANDOM_STATE),
    )


if not cfg.CONFIG_PATH.exists():
    raise SystemExit(f"Nema {cfg.CONFIG_PATH}. Prvo pokreni backend/tune_models.py.")
if not all((cfg.PROCESSED_FINAL / f).exists() for f in ("train.parquet", "test.parquet", "meta.json")):
    raise SystemExit(
        f"Nema kompletnih podataka u {cfg.PROCESSED_FINAL}. "
        "Pokreni backend/prepare_data.py --mode final."
    )

final_config = json.loads(cfg.CONFIG_PATH.read_text(encoding="utf-8"))
data_meta = json.loads((cfg.PROCESSED_FINAL / "meta.json").read_text(encoding="utf-8"))
if data_meta.get("mode") != "final":
    raise SystemExit(f"{cfg.PROCESSED_FINAL} nije pripremljen u 'final' modu (trening mora biti jan-sep).")

required_models = {"Dummy", "LogReg", "DecisionTree", "RandomForest"}
config_experiments = final_config.get("experiments", {})
for experiment, features in cfg.EXPERIMENTS.items():
    saved = config_experiments.get(experiment, {})
    if saved.get("features") != features:
        raise SystemExit(
            f"Konfiguracija za '{experiment}' ne odgovara aktivnim atributima. "
            "Ponovo pokreni backend/tune_models.py."
        )
    if set(saved.get("models", {})) != required_models:
        raise SystemExit(
            f"Konfiguracija za '{experiment}' nije potpuna. "
            "Pokreni backend/tune_models.py bez --models."
        )

columns = list(dict.fromkeys(cfg.FEATURES + [cfg.TARGET]))
for split in ("train", "test"):
    path = cfg.PROCESSED_FINAL / f"{split}.parquet"
    missing = sorted(set(columns) - set(pq.ParquetFile(path).schema.names))
    if missing:
        raise SystemExit(
            f"{path.name} nema potrebne kolone: {missing}. "
            "Regenerisi podatke komandom backend/prepare_data.py --mode final."
        )

train = pd.read_parquet(cfg.PROCESSED_FINAL / "train.parquet", columns=columns)
test = pd.read_parquet(cfg.PROCESSED_FINAL / "test.parquet", columns=columns)
y_train = train[cfg.TARGET].to_numpy()
y_test = test[cfg.TARGET].to_numpy()
print(
    f"Trening: {len(train):,} (kasni {y_train.mean():.2%}) | "
    f"Test: {len(test):,} (kasni {y_test.mean():.2%})"
)
print(f"Eksperimenti: osnovni ({len(cfg.FEATURES_BASE)}) i osnovni + TAIL ({len(cfg.FEATURES)} atributa)\n")

cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
rows = []
thresholds, params_meta = {}, {}
model_files = {
    "Dummy": "dummy_classifier",
    "LogReg": "logistic_regression",
    "DecisionTree": "decision_tree",
    "RandomForest": "random_forest",
}

for experiment, features in cfg.EXPERIMENTS.items():
    experiment_cfg = config_experiments[experiment]["models"]
    thresholds[experiment], params_meta[experiment] = {}, {}
    x_train, x_test = train[features], test[features]
    for model_name, stem in model_files.items():
        saved = experiment_cfg[model_name]
        params = {
            key: value for key, value in saved.items()
            if key not in {"threshold", "validation_f1", "validation_auc"}
        }
        threshold = saved["threshold"]
        model = build_model(model_name, params)
        time_fit = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - time_fit

        time_predict = time.perf_counter()
        probabilities = model.predict_proba(x_test)[:, 1]
        prediction_time = time.perf_counter() - time_predict
        predictions = (
            (probabilities >= threshold).astype("int8")
            if threshold is not None else model.predict(x_test)
        )
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        row = {
            "experiment": experiment,
            "algorithm": model_name,
            "n_features": len(features),
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "pr_auc": average_precision_score(y_test, probabilities),
            "training_time": training_time,
            "prediction_time": prediction_time,
            "threshold": threshold,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        }
        estimator = model[-1]
        if hasattr(estimator, "oob_decision_function_"):
            p_oob = estimator.oob_decision_function_[:, 1]
            valid = np.isfinite(p_oob)
            row["oob_auc"] = roc_auc_score(y_train[valid], p_oob[valid]) if valid.any() else np.nan

        filename = f"{stem}_{experiment}.joblib"
        joblib.dump(model, cfg.MODELS_DIR / filename, compress=3)
        rows.append(row)
        thresholds[experiment][model_name] = threshold
        params_meta[experiment][model_name] = params
        print(
            f"{experiment:<10} {model_name:<14} f1={row['f1_score']:.3f} "
            f"ROC-AUC={row['roc_auc']:.3f} PR-AUC={row['pr_auc']:.3f} | "
            f"trening {training_time:.1f}s"
        )

results = pd.DataFrame(rows)
results = results.assign(_f1=results["f1_score"].round(3)).sort_values(
    ["experiment", "_f1", "pr_auc"], ascending=[True, False, False]
).drop(columns="_f1")
results.to_csv(cfg.FINAL_COMPARISON_PATH, index=False)
cfg.MODELS_PATH.write_text(json.dumps({
    "features": cfg.EXPERIMENTS,
    "thresholds": thresholds,
    "params": params_meta,
}, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n=== POREDJENJE NA TEST SKUPU ===")
show = ["experiment", "algorithm", "n_features", "accuracy", "balanced_accuracy", "precision",
        "recall", "f1_score", "roc_auc", "pr_auc", "training_time", "prediction_time", "threshold"]
print(results[show].round(3).to_string(index=False))
print(f"\nTabela je sacuvana u: {cfg.FINAL_COMPARISON_PATH} | Modeli su sacuvani u: {cfg.MODELS_DIR}")
