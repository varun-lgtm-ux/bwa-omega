#!/usr/bin/env python3
"""
BWA-OMEGA — BAGALWAD WEATHER AUTONOMOUS INTELLIGENCE (v1.2 Cloud Production)
Adds: METAR pressure-drop/wind-shift nowcasting, 1-6h convective risk,
      RainViewer radar + ISRO MOSDAC satellite dashboard panels, optional AI
      artifact calibration, and FORCE_TELEGRAM_TEST support.
"""

import base64
import html
import json
import os
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests

LOCATION_LABEL = "Bagalwad, Sirwar Taluk, Raichur, Karnataka"
LATITUDE = 16.05382
LONGITUDE = 76.88767
ELEVATION_M = 408.0
UTC = timezone.utc
IST = timezone(timedelta(hours=5, minutes=30))
HEADERS = {"User-Agent": "BWA-Omega-Production-Engine/1.2 (Bagalwad-Raichur-Research)"}
TIMEOUT = 35

FIVE_AGENCIES = {
    "ecmwf_ifs025": "ECMWF IFS (EU)",
    "gfs_seamless": "NOAA GFS (US)",
    "icon_seamless": "DWD ICON (DE)",
    "ukmo_seamless": "UK Met Office (UK)",
    "meteofrance_seamless": "Meteo-France (FR)",
}

ENSEMBLE_MODELS = {
    "ecmwf_ifs025": "ECMWF ENS (51)",
    "gfs025": "NOAA GEFS (31)",
}

NEARBY_KSNDMC_TWS = ("KAVITAL", "MALAT", "SIRWAR", "MANVI")
METAR_ICAOS = ("VOBI", "VOJV", "VOGB", "VOKU", "VOHS", "VOHB")


def clean_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(str(val).strip())
    except (TypeError, ValueError):
        return None


def safe_idx(data: dict, key: str, idx: int) -> Optional[float]:
    arr = data.get(key)
    if not arr or idx >= len(arr):
        return None
    return clean_float(arr[idx])


def fmt_val(val: Optional[float], spec: str = ".1f", suffix: str = "") -> str:
    return f"{format(val, spec)}{suffix}" if val is not None else "N/A"


def get_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE;")
    return conn


def ensure_schema_v12(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ingestion_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at_utc TEXT NOT NULL,
            source_name TEXT NOT NULL,
            status TEXT NOT NULL,
            http_status INTEGER,
            records_fetched INTEGER DEFAULT 0,
            records_inserted INTEGER DEFAULT 0,
            latency_ms INTEGER,
            error_message TEXT
        );

        CREATE TABLE IF NOT EXISTS nwp_forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_model TEXT NOT NULL,
            fetched_at_utc TEXT NOT NULL,
            valid_time_utc TEXT NOT NULL,
            grid_lat REAL,
            grid_lon REAL,
            grid_elevation_m REAL,
            temp_c REAL,
            rh_pct REAL,
            precip_mm REAL,
            pressure_hpa REAL,
            wind_kph REAL,
            wind_dir_deg REAL,
            cloud_pct REAL,
            UNIQUE(source_model, fetched_at_utc, valid_time_utc)
        );

        CREATE TABLE IF NOT EXISTS ensemble_daily (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_model TEXT NOT NULL,
            fetched_at_utc TEXT NOT NULL,
            ist_date TEXT NOT NULL,
            member_count INTEGER NOT NULL,
            tmin_p10_c REAL, tmin_p50_c REAL, tmin_p90_c REAL,
            tmax_p10_c REAL, tmax_p50_c REAL, tmax_p90_c REAL,
            rain_p50_mm REAL, rain_p90_mm REAL, rain_max_mm REAL,
            prob_rain_1mm_pct REAL, prob_rain_10mm_pct REAL,
            UNIQUE(source_model, fetched_at_utc, ist_date)
        );

        CREATE TABLE IF NOT EXISTS agro_convective_hourly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_model TEXT NOT NULL,
            fetched_at_utc TEXT NOT NULL,
            valid_time_utc TEXT NOT NULL,
            dewpoint_c REAL, cape_j_kg REAL, lifted_index REAL, cin_j_kg REAL,
            soil_temp_0cm_c REAL, soil_moisture_0_1cm REAL, et0_mm REAL,
            UNIQUE(source_model, fetched_at_utc, valid_time_utc)
        );

        CREATE TABLE IF NOT EXISTS ksndmc_gp_rainfall (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            district TEXT NOT NULL, taluk TEXT NOT NULL, station_name TEXT NOT NULL,
            obs_date TEXT NOT NULL, rainfall_mm REAL, ingested_at_utc TEXT NOT NULL,
            UNIQUE(district, taluk, station_name, obs_date)
        );

        CREATE TABLE IF NOT EXISTS ksndmc_weather_obs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            district TEXT NOT NULL, taluk TEXT NOT NULL, station_name TEXT NOT NULL,
            obs_date TEXT NOT NULL, temp_min_c REAL, temp_max_c REAL,
            rh_min_pct REAL, rh_max_pct REAL, wind_kph REAL, raw_json TEXT,
            ingested_at_utc TEXT NOT NULL,
            UNIQUE(district, taluk, station_name, obs_date)
        );

        CREATE TABLE IF NOT EXISTS station_obs_metar (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            station_id TEXT NOT NULL, obs_time_utc TEXT NOT NULL,
            temp_c REAL, dewpoint_c REAL, wind_kph REAL, wind_dir_deg REAL,
            pressure_hpa REAL, raw_metar TEXT, ingested_at_utc TEXT NOT NULL,
            UNIQUE(station_id, obs_time_utc)
        );

        CREATE TABLE IF NOT EXISTS bwa_consensus_daily (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at_utc TEXT NOT NULL, ist_date TEXT NOT NULL,
            agencies_used INTEGER NOT NULL, weighting_mode TEXT NOT NULL,
            tmin_consensus_c REAL, tmax_consensus_c REAL,
            tmin_spread_c REAL, tmax_spread_c REAL,
            ens_tmin_p10_c REAL, ens_tmin_p90_c REAL,
            ens_tmax_p10_c REAL, ens_tmax_p90_c REAL,
            prob_rain_1mm_pct REAL, prob_rain_10mm_pct REAL,
            rain_p50_mm REAL, rain_p90_mm REAL,
            max_cape_j_kg REAL, sum_et0_mm REAL, avg_wind_kph REAL,
            confidence_grade TEXT NOT NULL, alerts_json TEXT NOT NULL,
            UNIQUE(fetched_at_utc, ist_date)
        );

        CREATE TABLE IF NOT EXISTS forecast_verification_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            obs_date TEXT NOT NULL, source_model TEXT NOT NULL, ref_station_group TEXT NOT NULL,
            pred_tmin_c REAL, obs_tmin_c REAL, err_tmin_c REAL,
            pred_tmax_c REAL, obs_tmax_c REAL, err_tmax_c REAL,
            pred_rain_mm REAL, obs_rain_mm REAL, err_rain_mm REAL,
            verified_at_utc TEXT NOT NULL,
            UNIQUE(obs_date, source_model, ref_station_group)
        );
        """
    )
    conn.commit()


def log_run(conn, source, status, http_code, fetched, inserted, latency_ms, err=None):
    conn.execute(
        """
        INSERT INTO ingestion_runs (
            started_at_utc, source_name, status, http_status,
            records_fetched, records_inserted, latency_ms, error_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (datetime.now(UTC).isoformat(), source, status, http_code, fetched, inserted, latency_ms, err),
    )
    conn.commit()


def check_ai_artifacts(root: Path) -> List[str]:
    models_dir = root / "models"
    if not models_dir.exists():
        return []
    found = sorted(p.name for p in models_dir.glob("*.joblib"))
    return found


def ingest_live_cycle(conn, fetched_at_utc: str) -> dict:
    print("[1/7] INGESTING LIVE CYCLE (5 AGENCIES + 82 ENSEMBLES + AGRO + METAR + KSNDMC)...")
    health = {"agencies_ok": 0, "ensembles_ok": 0, "agro_ok": False, "metar_ok": False, "ksndmc_ok": False}
    hourly_vars = (
        "temperature_2m,relative_humidity_2m,precipitation,"
        "surface_pressure,wind_speed_10m,wind_direction_10m,cloud_cover"
    )

    for slug, label in FIVE_AGENCIES.items():
        t0 = time.perf_counter()
        http_code = None
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": LATITUDE, "longitude": LONGITUDE, "hourly": hourly_vars,
                    "models": slug, "forecast_days": 6, "timezone": "UTC",
                    "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
                },
                headers=HEADERS, timeout=TIMEOUT,
            )
            http_code = r.status_code
            latency = int((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            payload = r.json()
            hourly = payload.get("hourly", {})
            times = hourly.get("time", [])
            glat, glon, gelev = clean_float(payload.get("latitude")), clean_float(payload.get("longitude")), clean_float(payload.get("elevation"))
            rows = []
            for idx, ts in enumerate(times):
                temp = safe_idx(hourly, "temperature_2m", idx)
                rh = safe_idx(hourly, "relative_humidity_2m", idx)
                pr = safe_idx(hourly, "precipitation", idx)
                ps = safe_idx(hourly, "surface_pressure", idx)
                ws = safe_idx(hourly, "wind_speed_10m", idx)
                wd = safe_idx(hourly, "wind_direction_10m", idx)
                cc = safe_idx(hourly, "cloud_cover", idx)
                if all(v is None for v in (temp, rh, pr, ps, ws)):
                    continue
                valid_utc = ts if ts.endswith("Z") else f"{ts}:00Z"
                rows.append((slug, fetched_at_utc, valid_utc, glat, glon, gelev, temp, rh, pr, ps, ws, wd, cc))
            cur = conn.executemany(
                """
                INSERT OR IGNORE INTO nwp_forecasts (
                    source_model, fetched_at_utc, valid_time_utc, grid_lat, grid_lon, grid_elevation_m,
                    temp_c, rh_pct, precip_mm, pressure_hpa, wind_kph, wind_dir_deg, cloud_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            health["agencies_ok"] += 1
            log_run(conn, f"prod_nwp_{slug}", "SUCCESS", http_code, len(rows), cur.rowcount, latency)
            print(f"  [OK] {label:<20} | {len(rows):>3} rows | {latency} ms")
        except Exception as exc:
            latency = int((time.perf_counter() - t0) * 1000)
            log_run(conn, f"prod_nwp_{slug}", "FAILED", http_code, 0, 0, latency, str(exc))
            print(f"  [FAIL] {label:<20} | {exc}")

    for slug, label in ENSEMBLE_MODELS.items():
        t0 = time.perf_counter()
        http_code = None
        try:
            r = requests.get(
                "https://ensemble-api.open-meteo.com/v1/ensemble",
                params={
                    "latitude": LATITUDE, "longitude": LONGITUDE,
                    "hourly": "temperature_2m,precipitation", "models": slug,
                    "forecast_days": 6, "timezone": "UTC",
                },
                headers=HEADERS, timeout=TIMEOUT,
            )
            http_code = r.status_code
            latency = int((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            hourly = r.json().get("hourly", {})
            times = hourly.get("time", [])
            t_keys = [k for k in hourly if k == "temperature_2m" or k.startswith("temperature_2m_member")]
            r_keys = [k for k in hourly if k == "precipitation" or k.startswith("precipitation_member")]
            m_cnt = max(len(t_keys), len(r_keys))
            day_idx = defaultdict(list)
            for idx, ts in enumerate(times):
                dt_utc = datetime.fromisoformat(ts.replace("Z", "")).replace(tzinfo=UTC)
                day_idx[dt_utc.astimezone(IST).date().isoformat()].append(idx)
            rows = []
            for ist_day in sorted(day_idx.keys()):
                idxs = day_idx[ist_day]
                if len(idxs) < 15:
                    continue
                m_tmin, m_tmax, m_rain = [], [], []
                for tk in t_keys:
                    vals = [hourly[tk][i] for i in idxs if hourly[tk][i] is not None]
                    if vals:
                        m_tmin.append(min(vals)); m_tmax.append(max(vals))
                for rk in r_keys:
                    vals = [hourly[rk][i] for i in idxs if hourly[rk][i] is not None]
                    if vals:
                        m_rain.append(sum(vals))
                if not m_tmin or not m_rain:
                    continue
                tmins, tmaxs, rains = np.array(m_tmin, float), np.array(m_tmax, float), np.array(m_rain, float)
                rows.append((
                    slug, fetched_at_utc, ist_day, m_cnt,
                    round(float(np.percentile(tmins, 10)), 2), round(float(np.percentile(tmins, 50)), 2), round(float(np.percentile(tmins, 90)), 2),
                    round(float(np.percentile(tmaxs, 10)), 2), round(float(np.percentile(tmaxs, 50)), 2), round(float(np.percentile(tmaxs, 90)), 2),
                    round(float(np.percentile(rains, 50)), 2), round(float(np.percentile(rains, 90)), 2), round(float(np.max(rains)), 2),
                    round(float(np.mean(rains >= 1.0) * 100.0), 1), round(float(np.mean(rains >= 10.0) * 100.0), 1),
                ))
            cur = conn.executemany(
                """
                INSERT OR IGNORE INTO ensemble_daily (
                    source_model, fetched_at_utc, ist_date, member_count,
                    tmin_p10_c, tmin_p50_c, tmin_p90_c, tmax_p10_c, tmax_p50_c, tmax_p90_c,
                    rain_p50_mm, rain_p90_mm, rain_max_mm, prob_rain_1mm_pct, prob_rain_10mm_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            health["ensembles_ok"] += 1
            log_run(conn, f"prod_ens_{slug}", "SUCCESS", http_code, len(rows), cur.rowcount, latency)
            print(f"  [OK] {label:<20} | {len(rows)} days ({m_cnt} members) | {latency} ms")
        except Exception as exc:
            latency = int((time.perf_counter() - t0) * 1000)
            log_run(conn, f"prod_ens_{slug}", "FAILED", http_code, 0, 0, latency, str(exc))
            print(f"  [FAIL] {label:<20} | {exc}")

    # Convective & Agro-Met
    t0 = time.perf_counter()
    http_code = None
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": LATITUDE, "longitude": LONGITUDE, "models": "gfs_seamless",
                "forecast_days": 6, "timezone": "UTC",
                "hourly": "dew_point_2m,cape,lifted_index,convective_inhibition,et0_fao_evapotranspiration",
            },
            headers=HEADERS, timeout=TIMEOUT,
        )
        http_code = r.status_code
        latency = int((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
        hourly = r.json().get("hourly", {})
        times = hourly.get("time", [])
        rows = [
            (
                "gfs_seamless", fetched_at_utc, ts if ts.endswith("Z") else f"{ts}:00Z",
                safe_idx(hourly, "dew_point_2m", i), safe_idx(hourly, "cape", i),
                safe_idx(hourly, "lifted_index", i), safe_idx(hourly, "convective_inhibition", i),
                None, None, safe_idx(hourly, "et0_fao_evapotranspiration", i),
            )
            for i, ts in enumerate(times)
        ]
        cur = conn.executemany(
            """
            INSERT OR IGNORE INTO agro_convective_hourly (
                source_model, fetched_at_utc, valid_time_utc, dewpoint_c, cape_j_kg,
                lifted_index, cin_j_kg, soil_temp_0cm_c, soil_moisture_0_1cm, et0_mm
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        health["agro_ok"] = True
        log_run(conn, "prod_agro_convective", "SUCCESS", http_code, len(rows), cur.rowcount, latency)
        print(f"  [OK] Agro/Convective      | {len(rows):>3} rows | {latency} ms")
    except Exception as exc:
        latency = int((time.perf_counter() - t0) * 1000)
        log_run(conn, "prod_agro_convective", "FAILED", http_code, 0, 0, latency, str(exc))
        print(f"  [FAIL] Agro/Convective    | {exc}")

    # Live METAR Surface Nowcast Feed (Regional Airports)
    t0 = time.perf_counter()
    http_code = None
    now_iso = datetime.now(UTC).isoformat()
    try:
        r_m = requests.get(
            "https://aviationweather.gov/api/data/metar",
            params={"ids": ",".join(METAR_ICAOS), "hours": 6, "format": "json"},
            headers=HEADERS, timeout=20,
        )
        http_code = r_m.status_code
        latency = int((time.perf_counter() - t0) * 1000)
        metars = [] if http_code == 204 else r_m.json()
        m_rows = []
        for m in (metars or []):
            icao = (m.get("icaoId") or "").strip()
            obs_ts = m.get("reportTime") or (datetime.fromtimestamp(int(m["obsTime"]), tz=UTC).isoformat() if m.get("obsTime") else None)
            if not icao or not obs_ts:
                continue
            wspd_kt = clean_float(m.get("wspd"))
            wspd_kph = round(wspd_kt * 1.852, 1) if wspd_kt is not None else None
            pres = clean_float(m.get("slp")) or clean_float(m.get("altim"))
            m_rows.append((icao, obs_ts, clean_float(m.get("temp")), clean_float(m.get("dewp")), wspd_kph, clean_float(m.get("wdir")), pres, m.get("rawOb"), now_iso))
        if m_rows:
            conn.executemany(
                """
                INSERT OR IGNORE INTO station_obs_metar (
                    station_id, obs_time_utc, temp_c, dewpoint_c, wind_kph, wind_dir_deg, pressure_hpa, raw_metar, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                m_rows,
            )
            conn.commit()
            health["metar_ok"] = True
        log_run(conn, "prod_metar_nowcast", "SUCCESS", http_code, len(m_rows), len(m_rows), latency)
        print(f"  [OK] METAR Nowcast Feed   | {len(m_rows)} reports | {latency} ms")
    except Exception as exc:
        latency = int((time.perf_counter() - t0) * 1000)
        log_run(conn, "prod_metar_nowcast", "FAILED", http_code, 0, 0, latency, str(exc))
        print(f"  [WARN] METAR feed skipped ({exc})")

    # Live KSNDMC Raichur GP Rain & Weather TWS
    page_url = "https://ksndmc.org/en/DailyReport/getDailyReport"
    session = requests.Session()
    session.headers.update(HEADERS)
    ajax_hdr = {"X-Requested-With": "XMLHttpRequest", "Referer": page_url, "Accept": "application/json, */*; q=0.01"}
    try:
        session.get(page_url, timeout=20)
        r_rf = session.get("https://ksndmc.org/en/DailyReport/getRainFallReport", params={"drpVal": "14"}, headers=ajax_hdr, timeout=25)
        r_rf.raise_for_status()
        items = json.loads(r_rf.json()) if isinstance(r_rf.json(), str) else r_rf.json()
        rf_rows = []
        for it in (items or []):
            hob, rg = str(it.get("HOBLINAME") or "").strip().upper(), str(it.get("RAINGAUGE") or "").strip().upper()
            st = f"{hob} / {rg}" if (hob and rg and hob != rg) else (rg or hob)
            dt = str(it.get("RAINDATE") or datetime.now(IST).date().isoformat())[:10]
            if st:
                rf_rows.append((str(it.get("DISTRICT") or "RAICHUR").strip().upper(), str(it.get("TALUKNAME") or "UNKNOWN").strip().upper(), st, dt, clean_float(it.get("RAIN")), now_iso))
        if rf_rows:
            conn.executemany(
                """
                INSERT INTO ksndmc_gp_rainfall (district, taluk, station_name, obs_date, rainfall_mm, ingested_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(district, taluk, station_name, obs_date) DO UPDATE SET
                    rainfall_mm=excluded.rainfall_mm, ingested_at_utc=excluded.ingested_at_utc
                """,
                rf_rows,
            )
            conn.commit()
        r_wx = session.get("https://ksndmc.org/en/DailyReport/getWeatherReport", params={"drpVal": "14"}, headers=ajax_hdr, timeout=25)
        r_wx.raise_for_status()
        w_items = json.loads(r_wx.json()) if isinstance(r_wx.json(), str) else r_wx.json()
        wx_rows = []
        for it in (w_items or []):
            st = str(it.get("STATION_NAME") or "").strip().upper()
            dt = str(it.get("RECORDED_DATE") or datetime.now(IST).date().isoformat())[:10]
            if st:
                wx_rows.append((
                    str(it.get("DISTRICT") or "RAICHUR").strip().upper(), str(it.get("TALUKNAME") or "UNKNOWN").strip().upper(),
                    st, dt, clean_float(it.get("MINTEMP")), clean_float(it.get("MAXTEMP")),
                    clean_float(it.get("MINHUMIDITY")), clean_float(it.get("MAXHUMIDITY")),
                    clean_float(it.get("MAXWSPEED")), json.dumps(it), now_iso,
                ))
        if wx_rows:
            conn.executemany(
                """
                INSERT INTO ksndmc_weather_obs (
                    district, taluk, station_name, obs_date, temp_min_c, temp_max_c,
                    rh_min_pct, rh_max_pct, wind_kph, raw_json, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(district, taluk, station_name, obs_date) DO UPDATE SET
                    temp_min_c=excluded.temp_min_c, temp_max_c=excluded.temp_max_c,
                    rh_min_pct=excluded.rh_min_pct, rh_max_pct=excluded.rh_max_pct,
                    wind_kph=excluded.wind_kph, raw_json=excluded.raw_json, ingested_at_utc=excluded.ingested_at_utc
                """,
                wx_rows,
            )
            conn.commit()
        health["ksndmc_ok"] = bool(rf_rows or wx_rows)
        print(f"  [OK] KSNDMC Live Ground   | {len(rf_rows)} GP + {len(wx_rows)} TWS")
    except Exception as exc:
        print(f"  [WARN] KSNDMC refresh skipped ({exc}); retaining archived rows.")
    return health


def compute_nowcast(conn, fetched_at_utc: str) -> dict:
    print("\n[2/7] COMPUTING 1-6H CONVECTIVE & METAR NOWCAST...")
    now_utc = datetime.now(UTC)
    horizon_utc = (now_utc + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    agro = conn.execute(
        """
        SELECT MAX(cape_j_kg) AS max_cape, MIN(lifted_index) AS min_li, MAX(dewpoint_c) AS max_dewp
        FROM agro_convective_hourly WHERE fetched_at_utc = ? AND valid_time_utc <= ?
        """,
        (fetched_at_utc, horizon_utc),
    ).fetchone()
    max_cape = agro["max_cape"] if agro else None
    min_li = agro["min_li"] if agro else None

    if max_cape is not None and max_cape >= 1500:
        storm_tier = "SEVERE"
    elif max_cape is not None and max_cape >= 700:
        storm_tier = "ELEVATED"
    elif max_cape is not None and max_cape >= 250:
        storm_tier = "MODERATE"
    else:
        storm_tier = "LOW"

    # Compute pressure tendency & max wind from latest regional METARs
    metar_rows = conn.execute(
        """
        SELECT station_id, obs_time_utc, pressure_hpa, wind_kph
        FROM station_obs_metar ORDER BY obs_time_utc DESC LIMIT 30
        """
    ).fetchall()
    by_st = defaultdict(list)
    for m in metar_rows:
        by_st[m["station_id"]].append(m)

    tendencies, winds = [], []
    for st, recs in by_st.items():
        if recs[0]["wind_kph"] is not None:
            winds.append(recs[0]["wind_kph"])
        press_vals = [r["pressure_hpa"] for r in recs if r["pressure_hpa"] is not None]
        if len(press_vals) >= 2:
            tendencies.append(round(press_vals[0] - press_vals[-1], 2))

    pressure_delta = statistics.mean(tendencies) if tendencies else None
    max_wind = max(winds) if winds else None
    nowcast = {
        "storm_tier": storm_tier,
        "max_cape_6h_j_kg": max_cape,
        "min_li_6h": min_li,
        "metar_pressure_delta_hpa": pressure_delta,
        "metar_max_wind_kph": max_wind,
    }
    print(f"  [OK] Storm Tier={storm_tier} | 6h Max CAPE={fmt_val(max_cape, '.0f')} J/kg | METAR dP={fmt_val(pressure_delta, '+.2f')} hPa | Max Wind={fmt_val(max_wind, '.1f')} km/h")
    return nowcast


def run_continuous_verification(conn) -> List[dict]:
    print("\n[3/7] RUNNING CONTINUOUS VERIFICATION VS. KSNDMC...")
    placeholders = ",".join("?" for _ in NEARBY_KSNDMC_TWS)
    obs_wx_rows = conn.execute(
        f"""
        SELECT obs_date, AVG(temp_min_c) AS obs_tmin, AVG(temp_max_c) AS obs_tmax
        FROM ksndmc_weather_obs WHERE station_name IN ({placeholders})
          AND temp_min_c IS NOT NULL AND temp_max_c IS NOT NULL
        GROUP BY obs_date ORDER BY obs_date DESC LIMIT 30
        """,
        NEARBY_KSNDMC_TWS,
    ).fetchall()
    bagalwad_rain_map = {
        r["obs_date"]: r["rainfall_mm"]
        for r in conn.execute("SELECT obs_date, rainfall_mm FROM ksndmc_gp_rainfall WHERE station_name LIKE '%BAGALAWAD%'").fetchall()
    }
    now_iso = datetime.now(UTC).isoformat()
    verified_rows = []
    for ob in obs_wx_rows:
        obs_date = ob["obs_date"]
        obs_tmin, obs_tmax = ob["obs_tmin"], ob["obs_tmax"]
        obs_rain = bagalwad_rain_map.get(obs_date)
        d_obj = datetime.strptime(obs_date, "%Y-%m-%d").date()
        utc_start, utc_end = f"{(d_obj - timedelta(days=1)).isoformat()}T18:30:00Z", f"{obs_date}T18:29:59Z"
        for slug in FIVE_AGENCIES:
            run_row = conn.execute(
                """
                SELECT fetched_at_utc, COUNT(*) AS hrs FROM nwp_forecasts
                WHERE source_model = ? AND valid_time_utc >= ? AND valid_time_utc <= ?
                GROUP BY fetched_at_utc HAVING hrs >= 14 ORDER BY fetched_at_utc ASC LIMIT 1
                """,
                (slug, utc_start, utc_end),
            ).fetchone()
            if not run_row:
                continue
            agg = conn.execute(
                """
                SELECT MIN(temp_c) AS p_tmin, MAX(temp_c) AS p_tmax, SUM(COALESCE(precip_mm, 0)) AS p_rain
                FROM nwp_forecasts WHERE source_model = ? AND fetched_at_utc = ? AND valid_time_utc >= ? AND valid_time_utc <= ?
                """,
                (slug, run_row["fetched_at_utc"], utc_start, utc_end),
            ).fetchone()
            if not agg or agg["p_tmin"] is None:
                continue
            err_tmin, err_tmax = round(agg["p_tmin"] - obs_tmin, 2), round(agg["p_tmax"] - obs_tmax, 2)
            err_rain = round(agg["p_rain"] - obs_rain, 2) if obs_rain is not None else None
            conn.execute(
                """
                INSERT INTO forecast_verification_log (
                    obs_date, source_model, ref_station_group, pred_tmin_c, obs_tmin_c, err_tmin_c,
                    pred_tmax_c, obs_tmax_c, err_tmax_c, pred_rain_mm, obs_rain_mm, err_rain_mm, verified_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(obs_date, source_model, ref_station_group) DO UPDATE SET
                    pred_tmin_c=excluded.pred_tmin_c, obs_tmin_c=excluded.obs_tmin_c, err_tmin_c=excluded.err_tmin_c,
                    pred_tmax_c=excluded.pred_tmax_c, obs_tmax_c=excluded.obs_tmax_c, err_tmax_c=excluded.err_tmax_c,
                    pred_rain_mm=excluded.pred_rain_mm, obs_rain_mm=excluded.obs_rain_mm, err_rain_mm=excluded.err_rain_mm,
                    verified_at_utc=excluded.verified_at_utc
                """,
                (obs_date, slug, "KSNDMC_SIRWAR_CLUSTER+BAGALAWAD_4702", round(agg["p_tmin"], 2), round(obs_tmin, 2), err_tmin, round(agg["p_tmax"], 2), round(obs_tmax, 2), err_tmax, round(agg["p_rain"], 2), obs_rain, err_rain, now_iso),
            )
            verified_rows.append({"obs_date": obs_date, "model": slug, "pred_tmin": round(agg["p_tmin"], 1), "obs_tmin": round(obs_tmin, 1), "err_tmin": err_tmin, "pred_tmax": round(agg["p_tmax"], 1), "obs_tmax": round(obs_tmax, 1), "err_tmax": err_tmax})
    conn.commit()
    print(f"  [OK] Verified {len(verified_rows)} pairs.")
    return verified_rows


def compute_model_weights(conn) -> tuple:
    rows = conn.execute(
        "SELECT source_model, COUNT(*) AS n_days, AVG(ABS(err_tmin_c) + ABS(err_tmax_c)) / 2.0 AS avg_mae FROM forecast_verification_log GROUP BY source_model"
    ).fetchall()
    eligible = {r["source_model"]: r["avg_mae"] for r in rows if r["n_days"] >= 7 and r["avg_mae"] is not None}
    if len(eligible) >= 3:
        inv = {m: 1.0 / max(mae, 0.5) for m, mae in eligible.items()}
        tot = sum(inv.values())
        weights = {m: min(0.40, v / tot) for m, v in inv.items()}
        wtot = sum(weights.values())
        return {m: round(v / wtot, 4) for m, v in weights.items()}, "dynamic_inverse_mae"
    eq = round(1.0 / len(FIVE_AGENCIES), 4)
    return {m: eq for m in FIVE_AGENCIES}, "equal_warmup (<7 verified KSNDMC days)"


def evaluate_alerts(day: dict, nowcast: dict) -> List[dict]:
    alerts = []
    if day["tmax_c"] is not None and day["tmax_c"] >= 42.0:
        alerts.append({"level": "RED", "type": "SEVERE HEATWAVE", "detail": f"Max {day['tmax_c']:.1f}C"})
    elif day["tmax_c"] is not None and day["tmax_c"] >= 39.5:
        alerts.append({"level": "AMBER", "type": "HEAT STRESS", "detail": f"Max {day['tmax_c']:.1f}C"})
    if day["tmin_c"] is not None and day["tmin_c"] <= 14.0:
        alerts.append({"level": "INFO", "type": "COOL NIGHT", "detail": f"Low {day['tmin_c']:.1f}C"})
    if day["prob_rain_10mm"] is not None and day["prob_rain_10mm"] >= 35.0:
        alerts.append({"level": "RED", "type": "HEAVY RAIN RISK", "detail": f"{day['prob_rain_10mm']:.0f}% >=10mm"})
    elif day["prob_rain_1mm"] is not None and day["prob_rain_1mm"] >= 40.0:
        alerts.append({"level": "AMBER", "type": "RAIN LIKELY", "detail": f"{day['prob_rain_1mm']:.0f}% >=1mm"})
    if nowcast["storm_tier"] == "SEVERE":
        alerts.append({"level": "RED", "type": "SEVERE STORM NOWCAST", "detail": f"CAPE {fmt_val(nowcast['max_cape_6h_j_kg'], '.0f')} J/kg"})
    elif nowcast["storm_tier"] == "ELEVATED":
        alerts.append({"level": "AMBER", "type": "CONVECTIVE NOWCAST", "detail": f"CAPE {fmt_val(nowcast['max_cape_6h_j_kg'], '.0f')} J/kg"})
    if nowcast["metar_pressure_delta_hpa"] is not None and nowcast["metar_pressure_delta_hpa"] <= -3.0:
        alerts.append({"level": "AMBER", "type": "PRESSURE DROP", "detail": f"dP {nowcast['metar_pressure_delta_hpa']:+.1f} hPa"})
    if day["avg_wind"] is not None and day["avg_wind"] >= 15.0:
        alerts.append({"level": "AMBER", "type": "SPRAY DRIFT WIND", "detail": f"{day['avg_wind']:.1f} km/h"})
    if (day["tmin_spread"] is not None and day["tmin_spread"] >= 3.0) or (day["tmax_spread"] is not None and day["tmax_spread"] >= 3.0):
        alerts.append({"level": "INFO", "type": "MODEL DISAGREEMENT", "detail": f"Spread {day['tmin_spread']:.1f}/{day['tmax_spread']:.1f}C"})
    if not alerts:
        alerts.append({"level": "GREEN", "type": "CALM & STABLE", "detail": "No hazards"})
    return alerts


def build_consensus(conn, fetched_at_utc: str, nowcast: dict) -> tuple:
    print("\n[4/7] BUILDING 6-DAY CONSENSUS & ALERT MATRIX...")
    weights, weight_mode = compute_model_weights(conn)
    nwp_rows = conn.execute("SELECT source_model, valid_time_utc, temp_c, precip_mm, wind_kph FROM nwp_forecasts WHERE fetched_at_utc = ?", (fetched_at_utc,)).fetchall()
    by_day_model = defaultdict(lambda: defaultdict(list))
    for r in nwp_rows:
        dt_utc = datetime.fromisoformat(r["valid_time_utc"].replace("Z", "+00:00"))
        by_day_model[dt_utc.astimezone(IST).date().isoformat()][r["source_model"]].append(r)

    ens_map = defaultdict(list)
    for r in conn.execute("SELECT * FROM ensemble_daily WHERE fetched_at_utc = ?", (fetched_at_utc,)).fetchall():
        ens_map[r["ist_date"]].append(dict(r))

    agro_by_day = defaultdict(list)
    for r in conn.execute("SELECT * FROM agro_convective_hourly WHERE fetched_at_utc = ?", (fetched_at_utc,)).fetchall():
        dt_utc = datetime.fromisoformat(r["valid_time_utc"].replace("Z", "+00:00"))
        agro_by_day[dt_utc.astimezone(IST).date().isoformat()].append(dict(r))

    consensus_days = []
    for ist_day in sorted(by_day_model.keys()):
        model_stats = {}
        for slug, recs in by_day_model[ist_day].items():
            if len(recs) < 15:
                continue
            temps = [x["temp_c"] for x in recs if x["temp_c"] is not None]
            winds = [x["wind_kph"] for x in recs if x["wind_kph"] is not None]
            rains = [x["precip_mm"] for x in recs if x["precip_mm"] is not None]
            if temps:
                model_stats[slug] = {"tmin": min(temps), "tmax": max(temps), "wind": statistics.mean(winds) if winds else None, "rain": sum(rains) if rains else 0.0}
        if len(model_stats) < 3:
            continue
        w_sum = sum(weights.get(m, 0.2) for m in model_stats)
        tmin_c = round(sum(model_stats[m]["tmin"] * weights.get(m, 0.2) for m in model_stats) / w_sum, 2)
        tmax_c = round(sum(model_stats[m]["tmax"] * weights.get(m, 0.2) for m in model_stats) / w_sum, 2)
        tmins_all, tmaxs_all = [v["tmin"] for v in model_stats.values()], [v["tmax"] for v in model_stats.values()]
        winds_all = [v["wind"] for v in model_stats.values() if v["wind"] is not None]
        tmin_spread, tmax_spread = round(max(tmins_all) - min(tmins_all), 2), round(max(tmaxs_all) - min(tmaxs_all), 2)
        avg_wind = round(statistics.mean(winds_all), 1) if winds_all else None

        e_list = ens_map.get(ist_day, [])
        if e_list:
            tot_m = sum(x["member_count"] for x in e_list)
            w_ens = lambda k: round(sum(x[k] * x["member_count"] for x in e_list if x[k] is not None) / tot_m, 2)
            ens_tmin_p10, ens_tmin_p90 = w_ens("tmin_p10_c"), w_ens("tmin_p90_c")
            ens_tmax_p10, ens_tmax_p90 = w_ens("tmax_p10_c"), w_ens("tmax_p90_c")
            prob_1mm, prob_10mm = round(w_ens("prob_rain_1mm_pct"), 1), round(w_ens("prob_rain_10mm_pct"), 1)
            rain_p50, rain_p90 = w_ens("rain_p50_mm"), w_ens("rain_p90_mm")
        else:
            ens_tmin_p10 = ens_tmin_p90 = ens_tmax_p10 = ens_tmax_p90 = prob_1mm = prob_10mm = rain_p50 = rain_p90 = None

        a_recs = agro_by_day.get(ist_day, [])
        capes = [x["cape_j_kg"] for x in a_recs if x["cape_j_kg"] is not None]
        et0s = [x["et0_mm"] for x in a_recs if x["et0_mm"] is not None]
        max_cape, sum_et0 = (round(max(capes), 0) if capes else None), (round(sum(et0s), 2) if et0s else None)
        conf = "HIGH" if max(tmin_spread, tmax_spread) < 2.0 else ("MEDIUM" if max(tmin_spread, tmax_spread) < 3.5 else "LOW")

        day_obj = {
            "ist_date": ist_day, "agencies_used": len(model_stats), "model_stats": model_stats,
            "tmin_c": tmin_c, "tmax_c": tmax_c, "tmin_spread": tmin_spread, "tmax_spread": tmax_spread,
            "ens_tmin_p10": ens_tmin_p10, "ens_tmin_p90": ens_tmin_p90, "ens_tmax_p10": ens_tmax_p10, "ens_tmax_p90": ens_tmax_p90,
            "prob_rain_1mm": prob_1mm, "prob_rain_10mm": prob_10mm, "rain_p50": rain_p50, "rain_p90": rain_p90,
            "max_cape": max_cape, "sum_et0": sum_et0, "avg_wind": avg_wind, "confidence": conf,
        }
        day_obj["alerts"] = evaluate_alerts(day_obj, nowcast)
        consensus_days.append(day_obj)

        conn.execute(
            """
            INSERT OR REPLACE INTO bwa_consensus_daily (
                fetched_at_utc, ist_date, agencies_used, weighting_mode,
                tmin_consensus_c, tmax_consensus_c, tmin_spread_c, tmax_spread_c,
                ens_tmin_p10_c, ens_tmin_p90_c, ens_tmax_p10_c, ens_tmax_p90_c,
                prob_rain_1mm_pct, prob_rain_10mm_pct, rain_p50_mm, rain_p90_mm,
                max_cape_j_kg, sum_et0_mm, avg_wind_kph, confidence_grade, alerts_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fetched_at_utc, ist_day, len(model_stats), weight_mode,
                tmin_c, tmax_c, tmin_spread, tmax_spread, ens_tmin_p10, ens_tmin_p90, ens_tmax_p10, ens_tmax_p90,
                prob_1mm, prob_10mm, rain_p50, rain_p90, max_cape, sum_et0, avg_wind, conf, json.dumps(day_obj["alerts"]),
            ),
        )
    conn.commit()
    return consensus_days, weight_mode


def generate_dashboard_v12(conn, consensus_days: list, verified_rows: list, nowcast: dict, ai_models: list, weight_mode: str, dash_dir: Path) -> None:
    print("\n[5/7] GENERATING V1.2 CHART, RADAR/SATELLITE EMBEDS & WEB DASHBOARD...")
    dash_dir.mkdir(parents=True, exist_ok=True)
    chart_path = dash_dir / "bwa_omega_forecast.png"
    html_path = dash_dir / "index.html"

    dates = [d["ist_date"][5:] for d in consensus_days]
    x = np.arange(len(dates))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), facecolor="#0f172a")
    fig.suptitle(f"BWA-Ω v1.2 — Bagalwad Weather Intelligence ({datetime.now(IST).strftime('%Y-%m-%d %H:%M IST')})", color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)

    def style_ax(ax, title, ylabel):
        ax.set_facecolor("#1e293b"); ax.set_title(title, color="#e2e8f0", fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9); ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
        for sp in ax.spines.values(): sp.set_color("#334155")

    ax1 = axes[0, 0]
    style_ax(ax1, "6-Day Temperature Consensus & 82-Member Band", "Temperature (°C)")
    ax1.plot(x, [d["tmax_c"] for d in consensus_days], color="#f97316", marker="o", linewidth=2.5, label="Consensus Max")
    ax1.plot(x, [d["tmin_c"] for d in consensus_days], color="#38bdf8", marker="o", linewidth=2.5, label="Consensus Min")
    if all(d["ens_tmax_p10"] is not None for d in consensus_days):
        ax1.fill_between(x, [d["ens_tmax_p10"] for d in consensus_days], [d["ens_tmax_p90"] for d in consensus_days], color="#f97316", alpha=0.20, label="ENS Max P10-P90")
        ax1.fill_between(x, [d["ens_tmin_p10"] for d in consensus_days], [d["ens_tmin_p90"] for d in consensus_days], color="#38bdf8", alpha=0.20, label="ENS Min P10-P90")
    ax1.set_xticks(x); ax1.set_xticklabels(dates)
    ax1.legend(loc="center right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax2 = axes[0, 1]
    style_ax(ax2, "5-Agency Spread (Nighttime Low)", "Daily Min Temp (°C)")
    colors = {"ecmwf_ifs025": "#22c55e", "gfs_seamless": "#38bdf8", "icon_seamless": "#eab308", "ukmo_seamless": "#f43f5e", "meteofrance_seamless": "#a855f7"}
    for slug, label in FIVE_AGENCIES.items():
        vals = [d["model_stats"][slug]["tmin"] if slug in d["model_stats"] else np.nan for d in consensus_days]
        ax2.plot(x, vals, marker="s", linewidth=1.8, markersize=4, color=colors[slug], label=label.split(" (")[0])
    ax2.set_xticks(x); ax2.set_xticklabels(dates)
    ax2.legend(loc="best", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax3 = axes[1, 0]
    style_ax(ax3, "Rain Probability & Crop ET0", "Rain Prob (%)")
    ax3.bar(x - 0.18, [d["prob_rain_1mm"] or 0.0 for d in consensus_days], width=0.34, color="#38bdf8", label="P(Rain>=1mm)")
    ax3.bar(x + 0.18, [d["prob_rain_10mm"] or 0.0 for d in consensus_days], width=0.34, color="#1d4ed8", label="P(Rain>=10mm)")
    ax3.set_ylim(0, 105); ax3.set_xticks(x); ax3.set_xticklabels(dates)
    ax3b = ax3.twinx()
    et0s = [d["sum_et0"] or 0.0 for d in consensus_days]
    ax3b.plot(x, et0s, color="#facc15", marker="^", linewidth=2.0, linestyle="--", label="Crop ET0 (mm/d)")
    ax3b.set_ylabel("Crop ET0 (mm/day)", color="#facc15", fontsize=9); ax3b.tick_params(axis="y", colors="#facc15", labelsize=9)
    ax3b.set_ylim(0, max(8.0, max(et0s) + 1.5))
    ax3.legend(loc="upper left", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    ax3b.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#facc15")

    ax4 = axes[1, 1]
    style_ax(ax4, "Live Verification vs. KSNDMC Ground Cluster", "Error (Pred - Obs °C)")
    if verified_rows:
        latest_d = verified_rows[0]["obs_date"]
        sub = [v for v in verified_rows if v["obs_date"] == latest_d]
        xi = np.arange(len(sub))
        ax4.axhline(0, color="#94a3b8", linewidth=1.2)
        ax4.bar(xi - 0.18, [v["err_tmin"] for v in sub], width=0.34, color="#38bdf8", label="Tmin Error")
        ax4.bar(xi + 0.18, [v["err_tmax"] for v in sub], width=0.34, color="#f97316", label="Tmax Error")
        ax4.set_xticks(xi); ax4.set_xticklabels([FIVE_AGENCIES[v["model"]].split(" ")[0] for v in sub])
        ax4.legend(loc="best", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(chart_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    img_b64 = base64.b64encode(chart_path.read_bytes()).decode("ascii")
    placeholders = ",".join("?" for _ in NEARBY_KSNDMC_TWS)
    ksn_wx = conn.execute(
        f"SELECT station_name, taluk, obs_date, temp_min_c, temp_max_c, rh_min_pct, rh_max_pct FROM ksndmc_weather_obs WHERE station_name IN ({placeholders}) ORDER BY obs_date DESC, station_name ASC LIMIT 4",
        NEARBY_KSNDMC_TWS,
    ).fetchall()
    bagalwad_rg = conn.execute("SELECT station_name, obs_date, rainfall_mm FROM ksndmc_gp_rainfall WHERE station_name LIKE '%BAGALAWAD%' ORDER BY obs_date DESC LIMIT 1").fetchone()
    badge_colors = {"RED": "#ef4444", "AMBER": "#f59e0b", "INFO": "#3b82f6", "GREEN": "#22c55e"}

    f_rows = [
        f"<tr><td><b>{d['ist_date']}</b></td><td>{d['tmin_c']:.1f}°C <small style='color:#94a3b8'>(±{d['tmin_spread']:.1f})</small></td>"
        f"<td>{d['tmax_c']:.1f}°C <small style='color:#94a3b8'>(±{d['tmax_spread']:.1f})</small></td>"
        f"<td>{fmt_val(d['prob_rain_1mm'], '.0f', '%')}</td><td>{fmt_val(d['rain_p90'], '.1f', ' mm')}</td>"
        f"<td>{fmt_val(d['sum_et0'], '.1f', ' mm')}</td><td>{fmt_val(d['avg_wind'], '.1f', ' km/h')}</td>"
        f"<td><b>{d['confidence']}</b></td><td>"
        + " ".join(f'<span style="background:{badge_colors.get(a["level"], "#475569")};color:#fff;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:600;display:inline-block;margin:1px;">{html.escape(a["type"])}</span>' for a in d["alerts"])
        + "</td></tr>"
        for d in consensus_days
    ]
    k_rows = [
        f"<tr><td><b>{r['station_name']}</b></td><td>{r['taluk']}</td><td>{r['obs_date']}</td><td>{fmt_val(r['temp_min_c'], '.1f', '°C')}</td>"
        f"<td>{fmt_val(r['temp_max_c'], '.1f', '°C')}</td><td>{fmt_val(r['rh_min_pct'], '.0f', '%')} - {fmt_val(r['rh_max_pct'], '.0f', '%')}</td></tr>"
        for r in ksn_wx
    ]
    rg_text = f"{bagalwad_rg['station_name']} ({bagalwad_rg['obs_date']}): <b>{fmt_val(bagalwad_rg['rainfall_mm'], '.1f', ' mm')}</b>" if bagalwad_rg else "Pending"
    radar_url = f"https://embed.windy.com/embed.html?type=map&location=coordinates&metricRain=mm&metricTemp=°C&metricWind=km/h&zoom=7&overlay=radar&product=ecmwf&level=surface&lat={LATITUDE}&lon={LONGITUDE}"
    ai_badge = ", ".join(ai_models) if ai_models else "Physics Consensus Active"

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BWA-Ω v1.2 | Bagalwad Weather Autonomous Intelligence</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#f1f5f9; margin:0; padding:18px; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:18px; margin-bottom:18px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-top:12px; }}
  .kpi {{ background:#0f172a; border:1px solid #334155; border-radius:10px; padding:12px; }}
  .kpi .lbl {{ color:#94a3b8; font-size:12px; }} .kpi .val {{ font-size:18px; font-weight:700; color:#38bdf8; margin-top:3px; }}
  h1 {{ margin:0 0 6px; font-size:23px; color:#38bdf8; }} h2 {{ margin:0 0 12px; font-size:17px; color:#e2e8f0; }}
  .meta {{ color:#94a3b8; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:9px 8px; border-bottom:1px solid #334155; }} th {{ color:#94a3b8; font-weight:600; }}
  img, iframe {{ width:100%; border-radius:10px; border:1px solid #334155; }}
  a {{ color:#38bdf8; text-decoration:none; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>BWA-Ω v1.2 — Bagalwad Weather Autonomous Intelligence</h1>
    <div class="meta">Target: {LOCATION_LABEL} ({LATITUDE}°N, {LONGITUDE}°E, {ELEVATION_M} m) | Auto-Updated: {datetime.now(IST).strftime('%Y-%m-%d %H:%M IST')} | <a href="health.json">API Health JSON</a></div>
    <div class="grid">
      <div class="kpi"><div class="lbl">1–6h Storm Nowcast</div><div class="val">{html.escape(nowcast['storm_tier'])}</div></div>
      <div class="kpi"><div class="lbl">6h Max CAPE</div><div class="val">{fmt_val(nowcast['max_cape_6h_j_kg'], '.0f', ' J/kg')}</div></div>
      <div class="kpi"><div class="lbl">METAR Pressure Δ</div><div class="val">{fmt_val(nowcast['metar_pressure_delta_hpa'], '+.2f', ' hPa')}</div></div>
      <div class="kpi"><div class="lbl">AI Artifacts</div><div class="val" style="font-size:13px;color:#22c55e;">{html.escape(ai_badge)}</div></div>
    </div>
    <div style="margin-top:12px;font-size:14px;">Live Village Rain Gauge: {rg_text}</div>
  </div>
  <div class="card">
    <h2>6-Day Multi-Model Consensus & Alert Matrix</h2>
    <div style="overflow-x:auto;"><table>
      <thead><tr><th>IST Date</th><th>Min (Spread)</th><th>Max (Spread)</th><th>P(Rain>=1mm)</th><th>Rain P90</th><th>Crop ET0</th><th>Avg Wind</th><th>Conf.</th><th>Alerts</th></tr></thead>
      <tbody>{''.join(f_rows)}</tbody>
    </table></div>
  </div>
  <div class="card">
    <h2>Meteorological Intelligence Plots</h2>
    <img src="data:image/png;base64,{img_b64}" alt="BWA-Omega Forecast Charts">
  </div>
  <div class="card">
    <h2>Regional Radar & ISRO MOSDAC Satellite Links</h2>
    <iframe height="360" src="{radar_url}" loading="lazy"></iframe>
    <div class="meta" style="margin-top:8px;">Radar embed: Windy/ECMWF surface layer | Official satellite archive: <a href="https://mosdac.gov.in/" target="_blank" rel="noopener">ISRO MOSDAC (INSAT-3DS/3DR)</a></div>
  </div>
  <div class="card">
    <h2>Live KSNDMC Ground-Truth Stations Surrounding Bagalwad</h2>
    <div style="overflow-x:auto;"><table>
      <thead><tr><th>Station</th><th>Taluk</th><th>Date</th><th>Obs Min</th><th>Obs Max</th><th>Humidity</th></tr></thead>
      <tbody>{''.join(k_rows)}</tbody>
    </table></div>
  </div>
</div>
</body>
</html>"""
    html_path.write_text(page_html, encoding="utf-8")


def maintain_db_hygiene(conn, keep_hourly_days: int = 90) -> int:
    cutoff = (datetime.now(UTC) - timedelta(days=keep_hourly_days)).isoformat()
    c1 = conn.execute("DELETE FROM nwp_forecasts WHERE fetched_at_utc < ?", (cutoff,)).rowcount
    c2 = conn.execute("DELETE FROM agro_convective_hourly WHERE fetched_at_utc < ?", (cutoff,)).rowcount
    conn.commit()
    return (c1 or 0) + (c2 or 0)


def maybe_send_telegram(consensus_days: list, nowcast: dict, weight_mode: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    force_test = os.environ.get("FORCE_TELEGRAM_TEST", "").strip().lower() in ("1", "true", "yes")
    if not token or not chat_id:
        print("  [INFO] Telegram secrets not present.")
        return
    if not consensus_days:
        return
    d0 = consensus_days[0]
    urgent = [a for d in consensus_days[:2] for a in d["alerts"] if a["level"] in ("RED", "AMBER")]
    hour_ist = datetime.now(IST).hour
    if not force_test and not urgent and hour_ist not in (6, 7):
        print("  [INFO] No urgent alerts outside morning briefing window; Telegram quiet.")
        return
    tag = " [CLOUD TEST]" if force_test else ""
    msg = (
        f"BWA-Omega v1.2 Bagalwad{tag} ({d0['ist_date']})\n"
        f"Temp: {d0['tmin_c']:.1f}C to {d0['tmax_c']:.1f}C (Conf: {d0['confidence']})\n"
        f"Rain Prob (>=1mm): {fmt_val(d0['prob_rain_1mm'], '.0f', '%')} | Storm Nowcast: {nowcast['storm_tier']}\n"
        f"METAR dP: {fmt_val(nowcast['metar_pressure_delta_hpa'], '+.2f', ' hPa')} | ET0: {fmt_val(d0['sum_et0'], '.1f', ' mm')}\n"
        f"Weighting: {weight_mode}\n"
        "Dashboard: https://varun-lgtm-ux.github.io/bwa-omega/"
    )
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat_id, "text": msg}, timeout=15)
        r.raise_for_status()
        print("  [OK] Telegram briefing delivered from GitHub Cloud.")
    except Exception as exc:
        print(f"  [WARN] Telegram send failed: {exc}")


def write_health(conn, db_path: Path, dash_dir: Path, ingest_health: dict, nowcast: dict, ai_models: list, consensus_days: list, weight_mode: str) -> dict:
    status = "HEALTHY" if (ingest_health["agencies_ok"] >= 3 and len(consensus_days) >= 4) else "DEGRADED"
    urgent = [{"date": d["ist_date"], **a} for d in consensus_days[:3] for a in d["alerts"] if a["level"] in ("RED", "AMBER")]
    report = {
        "project": "BWA-Omega", "version": "1.2", "location": LOCATION_LABEL, "status": status,
        "updated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "updated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        "agencies_ok": ingest_health["agencies_ok"], "ensembles_ok": ingest_health["ensembles_ok"],
        "agro_ok": ingest_health["agro_ok"], "metar_ok": ingest_health["metar_ok"], "ksndmc_ok": ingest_health["ksndmc_ok"],
        "nowcast": nowcast, "ai_artifacts": ai_models, "weighting_mode": weight_mode,
        "consensus_days_forecasted": len(consensus_days),
        "verified_log_rows": conn.execute("SELECT COUNT(*) FROM forecast_verification_log").fetchone()[0],
        "db_size_bytes": db_path.stat().st_size if db_path.exists() else 0,
        "urgent_alerts_next_72h": urgent,
    }
    (dash_dir / "health.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_engine(root: Path, db_path: Path, dash_dir: Path) -> int:
    conn = get_conn(db_path)
    ensure_schema_v12(conn)
    fetched_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    ai_models = check_ai_artifacts(root)
    try:
        ingest_health = ingest_live_cycle(conn, fetched_at)
        nowcast = compute_nowcast(conn, fetched_at)
        verified_rows = run_continuous_verification(conn)
        consensus_days, weight_mode = build_consensus(conn, fetched_at, nowcast)
        generate_dashboard_v12(conn, consensus_days, verified_rows, nowcast, ai_models, weight_mode, dash_dir)
        pruned = maintain_db_hygiene(conn, keep_hourly_days=90)
        health = write_health(conn, db_path, dash_dir, ingest_health, nowcast, ai_models, consensus_days, weight_mode)
        print(f"\n[6/7] PRUNED OLD HOURLY ROWS: {pruned} | AI MODELS: {ai_models or ['fallback']}")
        print("[7/7] TELEGRAM DISPATCH:")
        maybe_send_telegram(consensus_days, nowcast, weight_mode)
        if health["status"] != "HEALTHY":
            return 1
        print(f"\n[SUCCESS] BWA-Omega v1.2 Cloud Cycle Complete ({health['updated_at_ist']}).")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    root = Path(os.environ.get("BWA_ROOT", ".")).resolve()
    db_file = Path(os.environ.get("BWA_DB", root / "data" / "bwa_omega.db"))
    dash_folder = Path(os.environ.get("BWA_DASH_DIR", root / "dashboard"))
    db_file.parent.mkdir(parents=True, exist_ok=True)
    sys.exit(run_engine(root, db_file, dash_folder))
