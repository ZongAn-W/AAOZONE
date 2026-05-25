"""
Lightweight sea-ice + MERRA2 phase experiment.

This is a quick diagnostic experiment, not the full PredRNNv2 study. It aligns
NSIDC G02202 Arctic sea-ice concentration (SIC) with local MERRA2 T2M/SWGDN
fields and compares linear predictors:

  1. persistence: SIC(t) -> SIC(t+1)
  2. raw ridge: SIC(t), T(t), S(t) -> SIC(t+1)
  3. sincos ridge: raw + annual sin/cos phase
  4. SPHERE-lite ridge: SIC baseline phase terms + phase-modulated T/S terms

The goal is to test whether an annual phase front-end has a directional signal
on the sea-ice dataset before investing in heavier neural training.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np


ROOT = Path(r"E:\AAOzone")
SEAICE_DIR = ROOT / "Dataset" / "sea_ice" / "G02202_V6" / "north_2020_2021_for_merra"
MERRA_RAW = ROOT / "Dataset" / "MERRA2" / "raw"
OUT = ROOT / "Dataset" / "sea_ice" / "experiments" / "merra_sphere_lite"
OUT.mkdir(parents=True, exist_ok=True)

START = date(2020, 1, 1)
END = date(2021, 4, 1)

# Use a compact Arctic grid. Full G02202 is 448x304; striding keeps this quick.
SIC_STRIDE_Y = 8
SIC_STRIDE_X = 8
LAT_MIN = 60.0
RIDGE_LAMBDA = 1.0


@dataclass
class AlignedData:
    dates: np.ndarray
    sic: np.ndarray
    temp: np.ndarray
    solar: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    valid_mask: np.ndarray


def daterange(start: date, end: date):
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)


def decode_time_days(values, units):
    base_text = units.split("since", 1)[1].strip().split()[0]
    base = datetime.fromisoformat(base_text).date()
    return np.array([base + timedelta(days=float(v)) for v in values], dtype=object)


def normalize_lon(lon):
    return ((lon + 180.0) % 360.0) - 180.0


def nearest_indices(values, targets):
    values = np.asarray(values)
    out = np.empty(targets.shape, dtype=np.int32)
    for idx, target in np.ndenumerate(targets):
        out[idx] = int(np.argmin(np.abs(values - target)))
    return out


def load_sic_and_grid():
    ancillary = SEAICE_DIR / "G02202-ancillary-psn25-v06r00.nc"
    files = [
        SEAICE_DIR / "sic_psn25_20200101-20201231_v06r00.nc",
        SEAICE_DIR / "sic_psn25_20210101-20211231_v06r00.nc",
    ]

    with nc.Dataset(ancillary) as ds:
        lat_full = np.asarray(ds.variables["latitude"][:], dtype=np.float32)
        lon_full = normalize_lon(np.asarray(ds.variables["longitude"][:], dtype=np.float32))
        surface_type = np.asarray(ds.variables["surface_type"][:])

    y_idx = np.arange(0, lat_full.shape[0], SIC_STRIDE_Y)
    x_idx = np.arange(0, lat_full.shape[1], SIC_STRIDE_X)
    lat = lat_full[np.ix_(y_idx, x_idx)]
    lon = lon_full[np.ix_(y_idx, x_idx)]

    # Keep Arctic ocean-like cells north of LAT_MIN. Surface type metadata varies
    # across versions, so combine it with a data-derived validity mask later.
    region_mask = lat >= LAT_MIN

    sic_by_date = {}
    for path in files:
        with nc.Dataset(path) as ds:
            times = decode_time_days(ds.variables["time"][:], ds.variables["time"].units)
            var = ds.variables["cdr_seaice_conc"]
            for t_idx, day in enumerate(times):
                if day < START or day > END:
                    continue
                arr = np.ma.filled(var[t_idx, y_idx, :][:, x_idx], np.nan).astype(np.float32)
                # NetCDF reader returns scaled 0-1 values. Mask non-physical cells.
                arr[(arr < 0) | (arr > 1)] = np.nan
                sic_by_date[day] = arr

    dates = np.array([d for d in daterange(START, END) if d in sic_by_date], dtype=object)
    sic = np.stack([sic_by_date[d] for d in dates], axis=0)

    valid_fraction = np.mean(np.isfinite(sic), axis=0)
    valid_mask = region_mask & (valid_fraction > 0.95)
    # Replace remaining NaNs by local temporal climatology fallback.
    climatology = np.nanmean(sic, axis=0)
    sic = np.where(np.isfinite(sic), sic, climatology[None, :, :])
    sic = np.nan_to_num(sic, nan=0.0).astype(np.float32)
    return dates, sic, lat, lon, valid_mask


def merra_file(product, day):
    matches = sorted((MERRA_RAW / product).glob(f"MERRA2_*.tavg1_2d_{product}_Nx.{day:%Y%m%d}.nc4"))
    if not matches:
        return MERRA_RAW / product / f"MERRA2_*.tavg1_2d_{product}_Nx.{day:%Y%m%d}.nc4"
    return matches[0]


def load_merra_daily_fields(dates, target_lat, target_lon):
    sample = merra_file("slv", dates[0])
    with nc.Dataset(sample) as ds:
        merra_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        merra_lon = normalize_lon(np.asarray(ds.variables["lon"][:], dtype=np.float32))

    lat_idx = nearest_indices(merra_lat, target_lat)
    lon_idx = nearest_indices(merra_lon, target_lon)

    temp = []
    solar = []
    kept_dates = []
    missing = []
    for day in dates:
        slv = merra_file("slv", day)
        rad = merra_file("rad", day)
        if not slv.exists() or not rad.exists():
            missing.append(day.isoformat())
            continue
        with nc.Dataset(slv) as ds:
            t2m = np.ma.filled(ds.variables["T2M"][:], np.nan).astype(np.float32)
            t_daily = np.nanmean(t2m, axis=0)
        with nc.Dataset(rad) as ds:
            swgdn = np.ma.filled(ds.variables["SWGDN"][:], np.nan).astype(np.float32)
            s_daily = np.nanmean(swgdn, axis=0)
        temp.append(t_daily[lat_idx, lon_idx])
        solar.append(s_daily[lat_idx, lon_idx])
        kept_dates.append(day)

    if missing:
        print(f"Skipped {len(missing)} dates with missing MERRA2 files: {missing[:3]} ... {missing[-3:]}")
    return np.array(kept_dates, dtype=object), np.stack(temp).astype(np.float32), np.stack(solar).astype(np.float32)


def annual_phase_deg(day):
    start = date(day.year, 1, 1)
    end = date(day.year + 1, 1, 1)
    return ((day - start).days + 0.5) / ((end - start).days) * 360.0


def align_data():
    dates, sic, lat, lon, valid_mask = load_sic_and_grid()
    merra_dates, temp, solar = load_merra_daily_fields(dates, lat, lon)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sic_aligned = np.stack([sic[date_to_idx[d]] for d in merra_dates], axis=0)
    return AlignedData(merra_dates, sic_aligned, temp, solar, lat, lon, valid_mask)


def standardize_train_apply(train, test):
    mean = np.nanmean(train, axis=0, keepdims=True)
    std = np.nanstd(train, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def ridge_fit_predict(x_train, y_train, x_test, alpha):
    # Add intercept. Solve (X'X + alpha I) beta = X'y.
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    x_train = np.concatenate([np.ones((x_train.shape[0], 1)), x_train], axis=1)
    x_test = np.concatenate([np.ones((x_test.shape[0], 1)), x_test], axis=1)
    eye = np.eye(x_train.shape[1], dtype=np.float64)
    eye[0, 0] = 0.0
    beta = np.linalg.solve(x_train.T @ x_train + alpha * eye, x_train.T @ y_train)
    return x_test @ beta


def metrics(y_true, y_pred, mask):
    y_true = y_true[:, mask]
    y_pred = y_pred[:, mask]
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom > 1e-6, 2.0 * np.abs(err) / denom, 0.0)) * 100.0)
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "smape": smape, "r2": r2}


def make_features(data: AlignedData, kind: str):
    dates = data.dates[:-1]
    sic_t = data.sic[:-1]
    temp_t = data.temp[:-1]
    solar_t = data.solar[:-1]
    phases = np.array([annual_phase_deg(d) for d in dates], dtype=np.float32)
    rad = np.deg2rad(phases)
    sinp = np.sin(rad)[:, None, None]
    cosp = np.cos(rad)[:, None, None]

    channels = []
    if kind == "raw":
        channels = [sic_t, temp_t, solar_t]
    elif kind == "sincos":
        channels = [
            sic_t,
            temp_t,
            solar_t,
            np.broadcast_to(sinp, sic_t.shape),
            np.broadcast_to(cosp, sic_t.shape),
        ]
    elif kind == "sphere_lite":
        # Fixed SPHERE-like basis: target additive seasonal baseline terms plus
        # environment phase interactions. Ridge learns weights per flattened cell
        # through common coefficients, providing a fast directional diagnostic.
        channels = [
            sic_t,
            temp_t,
            solar_t,
            np.broadcast_to(sinp, sic_t.shape),
            np.broadcast_to(cosp, sic_t.shape),
            temp_t * sinp,
            temp_t * cosp,
            solar_t * sinp,
            solar_t * cosp,
            sic_t * sinp,
            sic_t * cosp,
        ]
    else:
        raise ValueError(kind)
    x = np.stack(channels, axis=-1)  # time, y, x, channel
    y = data.sic[1:]
    return dates, x, y


def flatten_samples(x, y, mask):
    x = x[:, mask, :]
    y = y[:, mask]
    return x.reshape(-1, x.shape[-1]), y.reshape(-1)


def run_experiment():
    data = align_data()
    dates = data.dates[:-1]

    # Train on 2020, test on 2021 available period.
    train_time = np.array([d.year == 2020 for d in dates])
    test_time = np.array([d.year == 2021 for d in dates])
    mask_all = data.valid_mask
    mask_miz = data.valid_mask & (np.nanmean(data.sic, axis=0) > 0.05) & (np.nanmean(data.sic, axis=0) < 0.95)

    y_true_test = None
    predictions = {}
    results = {
        "metadata": {
            "start": str(data.dates[0]),
            "end": str(data.dates[-1]),
            "n_days": int(len(data.dates)),
            "grid_shape": list(data.sic.shape[1:]),
            "valid_cells": int(mask_all.sum()),
            "miz_cells": int(mask_miz.sum()),
            "train_days": int(train_time.sum()),
            "test_days": int(test_time.sum()),
            "target": "next-day SIC",
            "features": "SIC, MERRA2 T2M, MERRA2 SWGDN, annual phase",
        },
        "metrics": {},
    }

    # Persistence baseline.
    _, _, y = make_features(data, "raw")
    y_pred_persist = data.sic[:-1][test_time]
    y_test = y[test_time]
    y_true_test = y_test
    predictions["persistence"] = y_pred_persist
    results["metrics"]["persistence_all"] = metrics(y_test, y_pred_persist, mask_all)
    results["metrics"]["persistence_miz"] = metrics(y_test, y_pred_persist, mask_miz)

    for kind in ("raw", "sincos", "sphere_lite"):
        _, x, y = make_features(data, kind)
        x_train, y_train = flatten_samples(x[train_time], y[train_time], mask_all)
        x_test, y_test_flat = flatten_samples(x[test_time], y[test_time], mask_all)

        x_train_std, x_test_std = standardize_train_apply(x_train, x_test)
        y_pred_flat = ridge_fit_predict(x_train_std, y_train, x_test_std, RIDGE_LAMBDA)

        y_pred = np.zeros_like(y[test_time], dtype=np.float32)
        y_pred[:, mask_all] = y_pred_flat.reshape(test_time.sum(), mask_all.sum())
        y_pred = np.clip(y_pred, 0.0, 1.0)
        predictions[kind] = y_pred
        results["metrics"][f"{kind}_all"] = metrics(y[test_time], y_pred, mask_all)
        results["metrics"][f"{kind}_miz"] = metrics(y[test_time], y_pred, mask_miz)

    np.savez_compressed(
        OUT / "seaice_merra_aligned_predictions.npz",
        dates=np.array([d.isoformat() for d in data.dates], dtype="U10"),
        test_dates=np.array([d.isoformat() for d in dates[test_time]], dtype="U10"),
        sic=data.sic.astype(np.float32),
        temp=data.temp.astype(np.float32),
        solar=data.solar.astype(np.float32),
        lat=data.lat.astype(np.float32),
        lon=data.lon.astype(np.float32),
        valid_mask=mask_all,
        miz_mask=mask_miz,
        y_true_test=y_true_test.astype(np.float32),
        **{f"pred_{k}": v.astype(np.float32) for k, v in predictions.items()},
    )
    with (OUT / "seaice_merra_sphere_lite_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved_dir={OUT}")


if __name__ == "__main__":
    run_experiment()
