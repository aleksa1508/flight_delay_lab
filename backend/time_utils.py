import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

# pretvara datum + HHMM u lokalno vrijeme - 2400 postaje 00:00 narednog dana
def make_local_datetime(date, hhmm):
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

# konvertuje lokalne timestampove u UTC, grupisano po aerodromu.
def local_to_utc(series, zones, airports):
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
