"""
Multi-lead sea-ice + MERRA2 phase experiment.

This script reuses the aligned arrays produced by
run_seaice_merra_sphere_lite_experiment.py and evaluates whether annual phase
features become more useful beyond the near-trivial next-day persistence task.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np


ROOT = Path(r"E:\AAOzone")
IN = ROOT / "Dataset" / "sea_ice" / "experiments" / "merra_sphere_lite" / "seaice_merra_aligned_predictions.npz"
OUT = ROOT / "Dataset" / "sea_ice" / "experiments" / "merra_sphere_lite"
RIDGE_LAMBDA = 1.0
LEADS = (1, 7, 14, 30)


def parse_date(value: str) -> date:
    return date.fromisoformat(str(value))


def annual_phase_deg(day: date) -> float:
    start = date(day.year, 1, 1)
    end = date(day.year + 1, 1, 1)
    return ((day - start).days + 0.5) / ((end - start).days) * 360.0


def standardize_train_apply(train, test):
    mean = np.nanmean(train, axis=0, keepdims=True)
    std = np.nanstd(train, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def ridge_fit_predict(x_train, y_train, x_test, alpha):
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


def make_features(dates, sic_t, temp_t, solar_t, kind):
    phases = np.array([annual_phase_deg(d) for d in dates], dtype=np.float32)
    rad = np.deg2rad(phases)
    sinp = np.sin(rad)[:, None, None]
    cosp = np.cos(rad)[:, None, None]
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
    return np.stack(channels, axis=-1)


def flatten_samples(x, y, mask):
    x = x[:, mask, :]
    y = y[:, mask]
    return x.reshape(-1, x.shape[-1]), y.reshape(-1)


def run():
    data = np.load(IN, allow_pickle=True)
    dates = np.array([parse_date(d) for d in data["dates"]], dtype=object)
    sic = data["sic"].astype(np.float32)
    temp = data["temp"].astype(np.float32)
    solar = data["solar"].astype(np.float32)
    valid_mask = data["valid_mask"].astype(bool)
    miz_mask = data["miz_mask"].astype(bool)

    results = {
        "metadata": {
            "source": str(IN),
            "date_start": str(dates[0]),
            "date_end": str(dates[-1]),
            "grid_shape": list(sic.shape[1:]),
            "valid_cells": int(valid_mask.sum()),
            "miz_cells": int(miz_mask.sum()),
            "target": "lead-day SIC",
            "train_rule": "target date in 2020",
            "test_rule": "input date in 2021",
        },
        "leads": {},
    }

    predictions = {}
    for lead in LEADS:
        input_dates = dates[:-lead]
        target_dates = dates[lead:]
        sic_t = sic[:-lead]
        temp_t = temp[:-lead]
        solar_t = solar[:-lead]
        y = sic[lead:]
        train_time = np.array([d.year == 2020 for d in target_dates])
        test_time = np.array([d.year == 2021 for d in input_dates])

        lead_results = {
            "train_days": int(train_time.sum()),
            "test_days": int(test_time.sum()),
            "input_start_test": str(input_dates[test_time][0]) if test_time.any() else None,
            "input_end_test": str(input_dates[test_time][-1]) if test_time.any() else None,
            "metrics": {},
        }

        y_test = y[test_time]
        y_persist = sic_t[test_time]
        lead_results["metrics"]["persistence_all"] = metrics(y_test, y_persist, valid_mask)
        lead_results["metrics"]["persistence_miz"] = metrics(y_test, y_persist, miz_mask)

        lead_predictions = {"persistence": y_persist.astype(np.float32)}
        for kind in ("raw", "sincos", "sphere_lite"):
            x = make_features(input_dates, sic_t, temp_t, solar_t, kind)
            x_train, y_train = flatten_samples(x[train_time], y[train_time], valid_mask)
            x_test, _ = flatten_samples(x[test_time], y[test_time], valid_mask)
            x_train_std, x_test_std = standardize_train_apply(x_train, x_test)
            y_pred_flat = ridge_fit_predict(x_train_std, y_train, x_test_std, RIDGE_LAMBDA)
            y_pred = np.zeros_like(y_test, dtype=np.float32)
            y_pred[:, valid_mask] = y_pred_flat.reshape(test_time.sum(), valid_mask.sum())
            y_pred = np.clip(y_pred, 0.0, 1.0)
            lead_predictions[kind] = y_pred
            lead_results["metrics"][f"{kind}_all"] = metrics(y_test, y_pred, valid_mask)
            lead_results["metrics"][f"{kind}_miz"] = metrics(y_test, y_pred, miz_mask)

        predictions[f"lead_{lead}_y_true"] = y_test.astype(np.float32)
        for name, pred in lead_predictions.items():
            predictions[f"lead_{lead}_pred_{name}"] = pred.astype(np.float32)
        results["leads"][str(lead)] = lead_results

    with (OUT / "seaice_merra_sphere_lite_lead_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT / "seaice_merra_sphere_lite_lead_predictions.npz", **predictions)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved_dir={OUT}")


if __name__ == "__main__":
    run()
