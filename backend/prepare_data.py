import argparse
import gc
import json
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

import config as cfg

USECOLS = [
    "YEAR", "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE", "FLIGHT_NUMBER",
    "TAIL_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE", "DEPARTURE_TIME", "DEPARTURE_DELAY",
    "SCHEDULED_ARRIVAL", "ARRIVAL_TIME", "SCHEDULED_TIME", "ELAPSED_TIME",
    "DISTANCE", "ARRIVAL_DELAY", "CANCELLED", "DIVERTED",
]
DTYPES = {
    "AIRLINE": "category", "TAIL_NUMBER": "category",
    "ORIGIN_AIRPORT": "str", "DESTINATION_AIRPORT": "str",
    "FLIGHT_NUMBER": "float32",
    "SCHEDULED_DEPARTURE": "float32", "DEPARTURE_TIME": "float32",
    "DEPARTURE_DELAY": "float32", "SCHEDULED_ARRIVAL": "float32",
    "ARRIVAL_TIME": "float32", "SCHEDULED_TIME": "float32",
    "ELAPSED_TIME": "float32", "DISTANCE": "float32",
    "ARRIVAL_DELAY": "float32",
}
AIRPORT_COLS = ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
IATA = r"[A-Z]{3}"
TEXT_COLS = ["airline", "origin", "dest", "route"]

TAIL_FEATURES = cfg.FEATURES_TAIL


def load_airport_lookup(path: Path):
    cols = ["AIRPORT_ID", "AIRPORT", "AIRPORT_IS_LATEST", "LATITUDE", "LONGITUDE"]
    lk = pd.read_csv(path, usecols=cols, dtype={"AIRPORT_ID": "str", "AIRPORT": "str"})
    lk = lk[lk["AIRPORT_IS_LATEST"].astype(str).eq("1")].copy()
    lk = lk.dropna(subset=["AIRPORT"])
    lk = lk.drop_duplicates("AIRPORT", keep="last")
    id_map = dict(zip(lk["AIRPORT_ID"], lk["AIRPORT"]))  # pravi se mapa "1212":"ASA"
    coords = lk.set_index("AIRPORT")[["LATITUDE", "LONGITUDE"]].to_dict("index") # mapa "ASA":{"LATITUDE": 40.6, "LONGITUDE": -40.6}
    return id_map, coords


def map_airports(df, id_map):
    for c in AIRPORT_COLS:
        numeric = df[c].map(id_map)
        df[c] = numeric.where(numeric.notna(), df[c])
    return df


def make_local_datetime(date, hhmm):
    """Pretvara datum + HHMM u naive lokalni timestamp; 2400 postaje 00:00 narednog dana."""
    v = pd.to_numeric(hhmm, errors="coerce")
    h = np.floor(v / 100)
    m = v % 100
    valid = v.notna() & h.between(0, 24) & m.between(0, 59) & ~((h == 24) & (m != 0))
    minutes = (h.where(h < 24, 0) * 60 + m).where(valid)
    ts = pd.to_datetime(date) + pd.to_timedelta(minutes, unit="m")
    next_day = (valid & (h == 24)).astype("int8")
    return ts + pd.to_timedelta(next_day, unit="D")


def timezone_map(coords):
    finder = TimezoneFinder()
    result = {}
    for airport, xy in coords.items():
        lat, lon = xy["LATITUDE"], xy["LONGITUDE"]
        if pd.notna(lat) and pd.notna(lon):
            try:
                result[airport] = finder.timezone_at(lat=float(lat), lng=float(lon))
            except Exception:
                result[airport] = None
    return result


def local_to_utc(series, zones, airports):
    """Konvertuje lokalne timestampove u UTC, grupisano po aerodromu."""
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    pairs = pd.DataFrame({"ts": series, "airport": airports}, index=series.index)
    for airport, part in pairs.groupby("airport", sort=False, observed=True):
        zone = zones.get(airport)
        if not zone:
            continue
        idx = part.index[part["ts"].notna()]
        if len(idx) == 0:
            continue
        try:
            localized = part.loc[idx, "ts"].dt.tz_localize(
                zone, ambiguous="NaT", nonexistent="shift_forward"
            ).dt.tz_convert("UTC")
            out.loc[idx] = localized
        except Exception:
            # Neispravni ili dvosmisleni DST zapisi ostaju NaT, ne pogadja se vreme.
            continue
    return out


def load_and_clean(path: Path, lookup_path: Path):
    print(f"[1/6] Ucitavanje {path} ...")
    id_map, coords = load_airport_lookup(lookup_path)
    df = pd.read_csv(path, usecols=USECOLS, dtype=DTYPES, low_memory=False)
    print(f"    ucitano: {len(df):,}")

    df = map_airports(df, id_map)
    dep_hour = (pd.to_numeric(df["SCHEDULED_DEPARTURE"], errors="coerce") // 100) % 24
    df["ORIGIN_FLIGHTS_HOUR"] = (
        df.groupby(["ORIGIN_AIRPORT", "YEAR", "MONTH", "DAY"], observed=True)["SCHEDULED_DEPARTURE"]
        .transform("size").astype("int16")
    )
    # Gustina po satu (racunanje preko privremenog kljuca, bez Python petlji).
    traffic_key = (
        df["ORIGIN_AIRPORT"].astype("string").fillna("?") + "|" +
        df["YEAR"].astype("string") + "|" + df["MONTH"].astype("string") + "|" +
        df["DAY"].astype("string") + "|" + dep_hour.astype("Int64").astype("string")
    )
    df["ORIGIN_FLIGHTS_HOUR"] = traffic_key.map(traffic_key.value_counts()).clip(upper=32767).astype("int16")
    del traffic_key

    ok = (df["ORIGIN_AIRPORT"].str.fullmatch(IATA, na=False) & df["DESTINATION_AIRPORT"].str.fullmatch(IATA, na=False))
    df = df.loc[ok].copy()
    df = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)]
    df = df.dropna(subset=["ARRIVAL_DELAY", "SCHEDULED_TIME", "DISTANCE"])
    df = df.reset_index(drop=True)
    print(f"    zavrseni, mapirani letovi: {len(df):,}")
    return df, coords


def add_tail_features(raw, coords):
    """Za svaki let pronalazi poslednji prethodni zavrseni let istog tail-a."""
    print("[2/6] Vremenske zone i prethodni letovi istog aviona ...")
    zones = timezone_map(coords)
    date = pd.to_datetime(dict(year=raw.YEAR, month=raw.MONTH, day=raw.DAY))
    scheduled_dep_local = make_local_datetime(date, raw["SCHEDULED_DEPARTURE"])
    actual_dep_local = make_local_datetime(date, raw["DEPARTURE_TIME"])

    # UTC trenutka planiranog polaska (trenutak predikcije).
    sched_utc = local_to_utc(scheduled_dep_local, zones, raw["ORIGIN_AIRPORT"])
    actual_dep_utc = local_to_utc(actual_dep_local, zones, raw["ORIGIN_AIRPORT"])

    # Ocekivani dolazak u UTC koristi stvarni polazak + elapsed time.
    expected_arrival_utc = actual_dep_utc + pd.to_timedelta(
        pd.to_numeric(raw["ELAPSED_TIME"], errors="coerce"), unit="m"
    )
    # ARRIVAL_TIME je lokalno vreme na odredisnom aerodromu. Biramo datum
    # najblizi ocekivanom UTC dolasku, proveravajuci tri susedna lokalna datuma.
    arr_hhmm = pd.to_numeric(raw["ARRIVAL_TIME"], errors="coerce")
    arr_base_date = expected_arrival_utc.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    arr_local_candidates = []
    for offset in (-1, 0, 1):
        candidate_date = arr_base_date + pd.Timedelta(days=offset)
        arr_local_candidates.append(make_local_datetime(candidate_date, arr_hhmm))
    # Konverzija kandidata u UTC po destinaciji; izaberi najblizi ocekivanom dolasku.
    # Obrada kandidata jedan po jedan smanjuje vršnu potrošnju RAM-a.
    best_delta = np.full(len(raw), np.inf, dtype="float64")
    arrival_utc = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    expected_ns = expected_arrival_utc.array.asi8
    expected_valid = expected_arrival_utc.notna().to_numpy()
    for candidate_local in arr_local_candidates:
        candidate_utc = local_to_utc(candidate_local, zones, raw["DESTINATION_AIRPORT"])
        candidate_ns = candidate_utc.array.asi8
        valid = candidate_utc.notna().to_numpy() & expected_valid
        distance = np.full(len(raw), np.inf, dtype="float64")
        distance[valid] = np.abs(candidate_ns[valid] - expected_ns[valid])
        better = distance < best_delta
        if better.any():
            arrival_utc.loc[better] = candidate_utc.loc[better]
            best_delta[better] = distance[better]
        del candidate_utc, candidate_ns, distance, valid, better
    arrival_utc.loc[~np.isfinite(best_delta)] = pd.NaT
    del arr_local_candidates, best_delta, expected_ns, expected_valid

    # Samo redovi sa tail-om i validnim stvarnim dolaskom mogu biti prethodni let.
    previous = pd.DataFrame({
        "TAIL_NUMBER": raw["TAIL_NUMBER"].astype("string"),
        "arrival_utc": arrival_utc,
        "prev_arrival_delay": raw["ARRIVAL_DELAY"].astype("float32"),
        "prev_departure_delay": raw["DEPARTURE_DELAY"].astype("float32"),
        "prev_was_delayed": (raw["ARRIVAL_DELAY"] >= cfg.DELAY_THRESHOLD).astype("float32"),
    })
    previous = previous.dropna(subset=["TAIL_NUMBER", "arrival_utc"])
    previous = previous.sort_values("arrival_utc", kind="mergesort")
    previous = previous.drop_duplicates(["TAIL_NUMBER", "arrival_utc"], keep="last")

    current = pd.DataFrame({
        "_row_id": np.arange(len(raw), dtype="int64"),
        "TAIL_NUMBER": raw["TAIL_NUMBER"].astype("string"),
        "scheduled_dep_utc": sched_utc,
    }).dropna(subset=["TAIL_NUMBER", "scheduled_dep_utc"])
    current = current.sort_values("scheduled_dep_utc", kind="mergesort")

    matched = pd.merge_asof(
        current, previous,
        left_on="scheduled_dep_utc", right_on="arrival_utc",
        by="TAIL_NUMBER", direction="backward", allow_exact_matches=False
    )
    matched["tail_hours_since_arrival"] = (
        matched["scheduled_dep_utc"] - matched["arrival_utc"]
    ).dt.total_seconds() / 3600.0
    matched = matched.rename(columns={
        "prev_arrival_delay": "tail_prev_arrival_delay",
        "prev_departure_delay": "tail_prev_departure_delay",
        "prev_was_delayed": "tail_prev_was_delayed",
    })
    result = pd.DataFrame(index=raw.index)
    for c in TAIL_FEATURES:
        result[c] = np.nan
    matched = matched.set_index("_row_id")
    result.loc[matched.index, TAIL_FEATURES] = matched[TAIL_FEATURES].to_numpy()
    result["tail_prev_was_delayed"] = result["tail_prev_was_delayed"].astype("float32")
    print(f"    letovi sa prepoznatim prethodnim zavrsenim letom: "
          f"{result['tail_prev_arrival_delay'].notna().sum():,}")
    del zones, sched_utc, actual_dep_utc, expected_arrival_utc
    gc.collect()
    return result


def add_base_features(raw):
    print("[3/6] Osnovni atributi ...")
    out = pd.DataFrame(index=raw.index)
    out["month"] = raw["MONTH"].astype("int8")
    out["day_of_week"] = raw["DAY_OF_WEEK"].astype("int8")
    out["is_weekend"] = raw["DAY_OF_WEEK"].isin([6, 7]).astype("int8")
    date = pd.to_datetime(dict(year=raw.YEAR, month=raw.MONTH, day=raw.DAY))
    out["_flight_date"] = date.dt.normalize()
    dep = pd.to_numeric(raw["SCHEDULED_DEPARTURE"], errors="coerce")
    arr = pd.to_numeric(raw["SCHEDULED_ARRIVAL"], errors="coerce")
    out["dep_hour"] = ((dep // 100) % 24).fillna(0).astype("int8")
    out["arr_hour"] = ((arr // 100) % 24).fillna(0).astype("int8")
    out["scheduled_time"] = raw["SCHEDULED_TIME"].astype("float32")
    out["distance"] = raw["DISTANCE"].astype("float32")
    out["origin_flights_hour"] = raw["ORIGIN_FLIGHTS_HOUR"].astype("int16")
    out["airline"] = raw["AIRLINE"].astype("string")
    out["origin"] = raw["ORIGIN_AIRPORT"].astype("string")
    out["dest"] = raw["DESTINATION_AIRPORT"].astype("string")
    out["route"] = out["origin"] + "_" + out["dest"]
    out["_arrival_delay"] = raw["ARRIVAL_DELAY"].astype("float32")
    out[cfg.TARGET] = (raw["ARRIVAL_DELAY"] >= cfg.DELAY_THRESHOLD).astype("int8")
    return out


def add_tail_to_features(feats, tail):
    for c in TAIL_FEATURES:
        feats[c] = tail[c].astype("float32")
    return feats


def split_by_month(df, mode):
    print(f"[5/6] Vremenska podjela ({mode}) ...")
    m = df["month"]
    if mode == "dev":
        masks = {
            "train": m <= cfg.DEV_TRAIN_LAST_MONTH,
            "val": m == cfg.VAL_MONTH,
            "test": m > cfg.VAL_MONTH,
        }
    else:
        masks = {
            "train": m <= cfg.FINAL_TRAIN_LAST_MONTH,
            "test": m > cfg.FINAL_TRAIN_LAST_MONTH,
        }
    parts = {n: df.loc[mask].reset_index(drop=True) for n, mask in masks.items()}
    for n, part in parts.items():
        if not len(part):
            raise ValueError(f"Skup {n} je prazan.")
        print(f"    {n}: {len(part):,} redova | delayed={part[cfg.TARGET].mean():.2%}")
    return parts


def smoothed_rate(keys, y, prior, smoothing):
    g = pd.DataFrame({"key": keys, "y": y}).groupby("key")["y"].agg(["sum", "count"])
    return (g["sum"] + smoothing * prior) / (g["count"] + smoothing)


def target_encode_train(train, col):
    """Trening red dobija target rate iskljucivo iz prethodnih datuma."""
    smoothing = cfg.TE_SMOOTHING
    work = pd.DataFrame({
        "key": train[col].astype("string").fillna("__MISSING__").to_numpy(),
        "date": train["_flight_date"].to_numpy(),
        "y": train[cfg.TARGET].to_numpy(dtype="float32"),
        "row": np.arange(len(train), dtype="int64"),
    })
    daily = work.groupby(["key", "date"], sort=False)["y"].agg(["sum", "count"]).reset_index()
    daily = daily.sort_values(["key", "date"], kind="mergesort")
    daily["ps"] = daily.groupby("key", sort=False)["sum"].cumsum() - daily["sum"]
    daily["pc"] = daily.groupby("key", sort=False)["count"].cumsum() - daily["count"]
    gd = work.groupby("date")["y"].agg(["sum", "count"]).reset_index().sort_values("date")
    gd["prior"] = (gd["sum"].cumsum() - gd["sum"]) / (gd["count"].cumsum() - gd["count"]).replace(0, np.nan)
    gd["prior"] = gd["prior"].fillna(0.5)
    daily = daily.merge(gd[["date", "prior"]], on="date", how="left")
    daily["rate"] = (daily["ps"] + smoothing * daily["prior"]) / (daily["pc"] + smoothing)
    enc = work[["key", "date", "row"]].merge(
        daily[["key", "date", "rate"]], on=["key", "date"], how="left"
    ).sort_values("row")["rate"].to_numpy(dtype="float32")
    prior = float(work["y"].mean())
    full = smoothed_rate(work["key"], work["y"], prior, smoothing)
    return enc, full, prior


def encode(parts):
    print("[6/6] Kodiranje kategorija ...")
    train = parts["train"]
    others = {k: v for k, v in parts.items() if k != "train"}
    meta = {"target_encoding": {}, "prior": float(train[cfg.TARGET].mean())}
    for col in ("airline", "origin", "dest", "route"):
        enc, full, prior = target_encode_train(train, col)
        train[f"{col}_delay_rate"] = enc
        for frame in others.values():
            frame[f"{col}_delay_rate"] = (
                frame[col].map(full).fillna(prior).astype("float32")
            )
        meta["target_encoding"][col] = {str(k): float(v) for k, v in full.items()}
    for name, frame in parts.items():
        parts[name] = frame.drop(columns=["_flight_date"])
    return meta


def save(parts, meta, out_dir, mode, sample):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in parts.items():
        for c in TEXT_COLS:
            if c in frame:
                frame[c] = frame[c].astype("category")
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    meta.update({
        "mode": mode, "sample": sample, "target": cfg.TARGET,
        "delay_threshold_min": cfg.DELAY_THRESHOLD,
        "features": cfg.FEATURES,
        "tail_features": TAIL_FEATURES,
        "tail_history": "latest completed same-tail flight arriving before current scheduled departure (UTC)",
        "n_rows": {k: len(v) for k, v in parts.items()},
        "delay_rate": {k: float(v[cfg.TARGET].mean()) for k, v in parts.items()},
    })
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Podaci sacuvani u {out_dir}")


def prepare_data(sample=None, out_path=None, mode="dev"):
    dataset = Path(kagglehub.dataset_download("usdot/flight-delays"))
    files = list(dataset.rglob("flights.csv"))
    if not files:
        raise FileNotFoundError(f"flights.csv nije pronadjen u {dataset}")
    
    out_dir = Path(out_path) if out_path else (cfg.PROCESSED_DEV if mode == "dev" else cfg.PROCESSED_FINAL)

    raw, coords = load_and_clean(files[0], cfg.AIRPORT_LOOKUP)
    tail = add_tail_features(raw, coords)
    feats = add_base_features(raw)
    del raw, coords
    gc.collect()

    feats = add_tail_to_features(feats, tail)
    del tail
    gc.collect()

    # TAIL atributi su vec izracunati nad svim letovima, pre uzorkovanja i podele.
    if sample is not None and sample < len(feats):
        feats = feats.sample(n=sample, random_state=cfg.RANDOM_STATE).sort_index().reset_index(drop=True)
        print(f"Nasumicni uzorak nakon racunanja TAIL atributa: {len(feats):,}")
    parts = split_by_month(feats, mode)
    del feats
    gc.collect()
    meta = encode(parts)
    save(parts, meta, out_dir, mode, sample)
    print("Priprema podataka zavrsena.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Priprema FlightDelay Lab podataka")
    parser.add_argument("--mode", choices=["dev", "final"], default="dev")
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    prepare_data(args.sample, args.out, args.mode)
