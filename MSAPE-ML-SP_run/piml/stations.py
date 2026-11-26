"""
GHCN-D station reader with quality control - pandas only (no TensorFlow).

The station folder mixes three layouts, and the first evaluation read them
naively and scored 11 K RMSE for AgERA5 itself:

  <country>/<ID>.csv                one station per file, metric, ISO dates
  vietnam/4294xxx.csv               NCEI bundles: ~14 stations per file
  vietnam/_original_imperial/*.csv  the same bundles in deg F and inches
  vietnam/by_station/<ID>.csv       the bundles split per station (metric)

and a few files write dates as d/m/Y. So this reader

  * skips any folder named *imperial* (the metric copies exist),
  * groups rows by STATION inside every file (never one lat/lon per file),
  * parses dates per file (ISO, d/m/Y or m/d/Y, decided from the values),
  * keeps ORIGINAL observations only: a non-empty *_ATTRIBUTES flag (the
    gap-filled rows of this "filled" set carry an empty flag),
  * still detects deg F / inches defensively (a TMAX median above 50),
  * removes physically impossible values, TMIN > TMAX days, and gross
    outliers (> 5 robust SDs from the station's own calendar-month median),
  * keeps one copy of each station (the one with most valid values).

Units out: TMAX/TMIN deg C, PRCP mm/day. Every removal is counted.

Oct 29 2026: the "filled" set (obs_validation/ghcnd_1981_2014_filled) has DATE values that drift from the observation days
(5_evaluate/diag_station_lag.py: TH000048300 9 days late by 2005), so the default is now the ORIGINAL NCEI files
(obs_validation/ghcnd_original_ncei, one station per file, values in tenths of deg C / mm). This reader
  * converts tenths when a file stores integer tenths (TMAX median > 100),
  * drops values whose GHCN quality flag (2nd field of *_ATTRIBUTES "M,Q,S") is set.
"""
from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

log = logging.getLogger("MSAPE-ML-SP.PIML.stations")

VARS = ("TMAX", "TMIN", "PRCP")
RANGE = {"TMAX": (5.0, 48.0), "TMIN": (-5.0, 35.0), "PRCP": (0.0, 500.0)}
MAD_K = 5.0            # robust-SD multiple for the gross-outlier test
MAD_FLOOR = {"TMAX": 0.7, "TMIN": 0.7}   # deg C; PRCP is not outlier-tested


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO, d/m/Y or m/d/Y - decided per file from the values themselves."""
    s = s.astype(str).str.strip()
    if s.str.contains("-").all():
        return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    parts = s.str.split("/", expand=True)
    if parts.shape[1] != 3:
        return pd.to_datetime(s, errors="coerce")
    a = pd.to_numeric(parts[0], errors="coerce")
    b = pd.to_numeric(parts[1], errors="coerce")
    if (a > 12).any():
        fmt = "%d/%m/%Y"
    elif (b > 12).any():
        fmt = "%m/%d/%Y"
    else:                                   # ambiguous: this set is day-first
        fmt = "%d/%m/%Y"
        log.warning("ambiguous d/m vs m/d dates; assuming day-first")
    return pd.to_datetime(s, format=fmt, errors="coerce")


def _original(g: pd.DataFrame, v: str) -> pd.Series:
    """Original (not gap-filled) value with no GHCN quality flag."""
    a = g.get(v + "_ATTRIBUTES")
    if a is None:
        return pd.Series(True, index=g.index)
    s = a.astype(str)
    present = a.notna() & (s.str.strip() != "") & (s != "nan")
    qflag = s.str.split(",").str[1].fillna("").str.strip()
    return present & (qflag == "")


def _outliers(x: pd.Series) -> pd.Series:
    """True where x is > MAD_K robust SDs from its calendar-month median."""
    m = x.groupby(x.index.month)
    med = m.transform("median")
    mad = m.transform(lambda z: np.median(np.abs(z - np.median(z))))
    sd = np.maximum(1.4826 * mad, MAD_FLOOR[x.name])
    return (x - med).abs() > MAD_K * sd


def read_stations(sdir: str | Path) -> List[Dict]:
    """All stations under sdir, quality-controlled. Returns a list of
    {station, name, lat, lon, elev, file, imperial, TMAX/TMIN/PRCP: Series}."""
    files = sorted(set(glob.glob(str(Path(sdir) / "**" / "*.csv"), recursive=True)))
    files = [f for f in files if "imperial" not in f.lower()]
    stats = {"files": len(files), "rows_bad_date": 0, "imperial_stations": 0,
             **{f"{v}_{k}": 0 for v in VARS for k in ("orig", "range", "order", "outlier")}}
    best: Dict[str, Dict] = {}
    for fp in files:
        try:
            df = pd.read_csv(fp, low_memory=False)
        except Exception as e:                          # pragma: no cover
            log.warning("skip %s: %s", fp, e)
            continue
        df.columns = [c.strip('"').upper() for c in df.columns]
        if not {"STATION", "DATE", "LATITUDE", "LONGITUDE"} <= set(df.columns):
            continue
        df["_date"] = parse_dates(df["DATE"])
        stats["rows_bad_date"] += int(df["_date"].isna().sum())
        df = df[df["_date"].notna()]
        for sid, g in df.groupby("STATION"):
            g = g.drop_duplicates("_date").set_index("_date").sort_index()
            rec = {"station": str(sid), "file": fp,
                   "name": str(g["NAME"].iloc[0]) if "NAME" in g else "",
                   "lat": float(pd.to_numeric(g["LATITUDE"], errors="coerce").median()),
                   "lon": float(pd.to_numeric(g["LONGITUDE"], errors="coerce").median()),
                   "elev": float(pd.to_numeric(g["ELEVATION"], errors="coerce").median())
                   if "ELEVATION" in g else np.nan}
            raw = {}
            for v in VARS:
                if v not in g:
                    continue
                x = pd.to_numeric(g[v], errors="coerce")
                keep = _original(g, v) & x.notna()
                stats[f"{v}_orig"] += int(keep.sum())
                raw[v] = x.where(keep).rename(v)
            tenths = "TMAX" in raw and raw["TMAX"].notna().any() and raw["TMAX"].median() > 100 and \
                bool((raw["TMAX"].dropna() % 1 == 0).all())
            if tenths:                               # NCEI original files: tenths of deg C and of mm
                stats["tenths_stations"] = stats.get("tenths_stations", 0) + 1
                for v in raw:
                    raw[v] = raw[v] / 10.0
            imperial = any(v in raw and raw[v].median() > 50 for v in ("TMAX", "TMIN"))
            if imperial:
                stats["imperial_stations"] += 1
                for v in ("TMAX", "TMIN"):
                    if v in raw:
                        raw[v] = (raw[v] - 32.0) * 5.0 / 9.0
                if "PRCP" in raw:
                    raw["PRCP"] = raw["PRCP"] * 25.4
            rec["imperial"] = imperial
            for v, x in raw.items():
                lo, hi = RANGE[v]
                bad = x.notna() & ((x < lo) | (x > hi))
                stats[f"{v}_range"] += int(bad.sum())
                raw[v] = x.where(~bad)
            if "TMAX" in raw and "TMIN" in raw:
                bad = raw["TMIN"] > raw["TMAX"]
                stats["TMAX_order"] += int(bad.sum()); stats["TMIN_order"] += int(bad.sum())
                raw["TMAX"] = raw["TMAX"].where(~bad); raw["TMIN"] = raw["TMIN"].where(~bad)
            for v in ("TMAX", "TMIN"):
                if v in raw and raw[v].notna().sum() > 60:
                    x = raw[v].dropna()
                    bad = _outliers(x)
                    stats[f"{v}_outlier"] += int(bad.sum())
                    raw[v] = raw[v].where(~bad.reindex(raw[v].index, fill_value=False))
            n = 0
            for v, x in raw.items():
                x = x.dropna()
                if len(x):
                    rec[v] = x
                    n += len(x)
            rec["n_values"] = n
            if n and (sid not in best or n > best[sid]["n_values"]):
                best[sid] = rec
    out = list(best.values())
    stats["stations"] = len(out)
    log.info("stations: %s", stats)
    read_stations.last_stats = stats
    return out
