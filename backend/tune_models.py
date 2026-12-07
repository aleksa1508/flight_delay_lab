import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, 
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import config as cfg

DT_BASE = dict(max_depth=12, min_samples_leaf=100)
RF_BASE = dict(n_estimators=100, max_depth=18, min_samples_leaf=100, max_features="sqrt")
MODEL_PARAMS = {
    "Dummy": [],
    "LogReg": ["C"],
    "DecisionTree": ["max_depth", "min_samples_leaf"],
    "RandomForest": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
}
INT_PARAMS = {"max_depth", "min_samples_leaf", "n_estimators"}
MODEL_NAMES = tuple(MODEL_PARAMS)


def best_f1_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if len(thresholds) == 0:
        return 0.5
    scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(scores))])


def build_model(name, params):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "Dummy":
        return make_pipeline(imputer, DummyClassifier(strategy="prior"))
    if name == "LogReg":
        return make_pipeline(
            imputer, StandardScaler(),
            LogisticRegression(C=params["C"], max_iter=1000, class_weight="balanced",
                               random_state=cfg.RANDOM_STATE, solver="lbfgs"),
        )
    if name == "DecisionTree":
        return make_pipeline(
            imputer,
            DecisionTreeClassifier(**params, class_weight="balanced", random_state=cfg.RANDOM_STATE),
        )
    return make_pipeline(
        imputer,
        RandomForestClassifier(**params, n_jobs=-1, oob_score=True,
                               class_weight="balanced", random_state=cfg.RANDOM_STATE),
    )


def run_experiment(train, val, features, model_name, params, variant):
    missing = [c for c in features if c not in train.columns or c not in val.columns]
    if missing:
        raise ValueError(f"Nedostaju atributi za {variant}: {missing}")
    
    x_train = train[features]
    x_val = val[features]
    y_train = train[cfg.TARGET].astype("int8")
    y_val = val[cfg.TARGET].astype("int8")

    model = build_model(model_name, params)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - start
    p_train = model.predict_proba(x_train)[:, 1]
    p_val = model.predict_proba(x_val)[:, 1]

    # prag se bira na validaciji
    threshold = None if model_name == "Dummy" else best_f1_threshold(y_val, p_val)
    pred = model.predict(x_val) if threshold is None else (p_val >= threshold).astype("int8")
    row = {
        "experiment": variant, "model": model_name,
        "features": json.dumps(features), **params,
        "auc_train": roc_auc_score(y_train, p_train),
        "auc_val": roc_auc_score(y_val, p_val),
        "pr_auc": average_precision_score(y_val, p_val),
        "threshold": threshold,
        "accuracy": accuracy_score(y_val, pred),
        "balanced_accuracy": balanced_accuracy_score(y_val, pred),
        "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
        "f1": f1_score(y_val, pred, zero_division=0),
        "fit_duration_sec": fit_seconds,
        "n_features": len(features),
    }
    row["auc_gap"] = row["auc_train"] - row["auc_val"]
    estimator = model[-1]
    if hasattr(estimator, "oob_decision_function_"):
        oob = estimator.oob_decision_function_[:, 1]
        valid = np.isfinite(oob)
        row["auc_oob"] = roc_auc_score(y_train.to_numpy()[valid], oob[valid]) if valid.any() else np.nan
    return row


def save_best_config(results, path):
    config = {"experiments": {}}
    for experiment, features in cfg.EXPERIMENTS.items():
        models = {}
        subset = results[results["experiment"] == experiment]
        for model_name in MODEL_PARAMS:
            candidates = subset[subset["model"] == model_name].copy()
            if candidates.empty:
                continue
            best = candidates.sort_values(["f1", "auc_gap"], ascending=[False, True]).iloc[0]
            params = {}
            for col in MODEL_PARAMS[model_name]:
                value = best[col]
                if pd.notna(value):
                    params[col] = int(value) if col in INT_PARAMS else (
                        value if isinstance(value, str) else float(value)
                    )
            models[model_name] = {
                **params,
                "threshold": None if pd.isna(best["threshold"]) else float(best["threshold"]),
                "validation_f1": float(best["f1"]),
                "validation_auc": float(best["auc_val"]),
            }
        config["experiments"][experiment] = {"features": features, "models": models}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Poredjenje osnovnih atributa i osnovnih atributa + TAIL")
    parser.add_argument("--data", type=Path, default=cfg.PROCESSED_DEV)
    parser.add_argument("--out", type=Path, default=cfg.TUNING_PATH)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    args = parser.parse_args()

    train_path = args.data / "train.parquet"
    val_path = args.data / "val.parquet"
    if not train_path.exists() or not val_path.exists():
        raise SystemExit(f"Nedostaju train.parquet/val.parquet u {args.data}. Pokreni prepare_data.py --mode dev")

    all_features = list(dict.fromkeys(cfg.FEATURES + [cfg.TARGET]))
    train = pd.read_parquet(train_path, columns=all_features)
    val = pd.read_parquet(val_path, columns=all_features)
    print(f"Trening: {len(train):,} | validacija: {len(val):,}")
    print(f"Udeo kasnjenja: train={train[cfg.TARGET].mean():.2%}, val={val[cfg.TARGET].mean():.2%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    models = {
        "Dummy": {},
        "LogReg": {"C": 1.0},
        "DecisionTree": DT_BASE,
        "RandomForest": RF_BASE,
    }

    for variant, features in cfg.EXPERIMENTS.items():
        for model_name in args.models:
            row = run_experiment(
                train, val, features, model_name, models[model_name],
                variant,
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(
                f"{variant:<12} {model_name:<13} "
                f"AUC={row['auc_val']:.3f} PR-AUC={row['pr_auc']:.3f} "
                f"F1={row['f1']:.3f} P={row['precision']:.3f} "
                f"R={row['recall']:.3f} gap={row['auc_gap']:+.3f}"
            )

    results = pd.DataFrame(rows)
    show = ["experiment", "model", "auc_val", "pr_auc", "precision", "recall", "f1", "auc_gap", "fit_duration_sec"]
    print("\n=== NAJBOLJI REZULTATI NA VALIDACIJI ===")
    print(results.sort_values(["f1", "auc_gap"], ascending=[False, True])[show].head(20).round(3).to_string(index=False))
    save_best_config(results, cfg.CONFIG_PATH)
    print(f"\nRezultati: {args.out}")
    print(f"Najbolje konfiguracije: {cfg.CONFIG_PATH}")


if __name__ == "__main__":
    main()
