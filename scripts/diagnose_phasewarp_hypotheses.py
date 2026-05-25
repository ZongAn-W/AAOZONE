"""Diagnostics for three PhaseWarp mechanism hypotheses.

The script uses the full Mars horizon=7 Raw/PhaseWarp experiment and writes a
fresh, non-destructive diagnostic bundle under experiments/.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


ROOT = Path(r"E:\AAOzone")
MODEL_DIR = ROOT / "models" / "训练模型"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import predrnnv2_phasewarp_compare as mars
from phase_warp_frontend import UVST_TO_ATTR_SUFFIX


RUN_DIR = ROOT / "experiments" / "phase_conditioned_amp_mars_20260510_155457_full_horizon7_15ep"
RAW_PATH = RUN_DIR / "results" / "predrnnv2_raw_o3_uvst.pth"
PHASE_PATH = RUN_DIR / "results" / "predrnnv2_phasewarp_o3_uvst.pth"
HYSTERESIS_CSV = ROOT / "figures" / "phase_hysteresis" / "hysteresis_diagnostics.csv"


def fresh_output_dir():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "experiments" / f"phasewarp_hypothesis_diagnostics_{stamp}_mars_h7"
    counter = 1
    while out_dir.exists():
        out_dir = ROOT / "experiments" / f"phasewarp_hypothesis_diagnostics_{stamp}_mars_h7_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


def load_hysteresis_rows():
    rows = []
    with HYSTERESIS_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["planet"] != "Mars":
                continue
            item = {
                "region": row["region"],
                "env": row["env"],
                "loop_area": float(row["loop_area"]),
                "branch_gap": float(row["branch_gap"]) if row["branch_gap"].lower() != "nan" else np.nan,
            }
            rows.append(item)
    return rows


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    ranks = np.empty_like(values, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def corr(values_x, values_y, method="pearson"):
    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    if method == "spearman":
        x = rankdata(x)
        y = rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def latitudes(lat_size):
    return np.linspace(-90.0, 90.0, lat_size, dtype=np.float32)


def region_masks(lat):
    return {
        "Global": np.ones_like(lat, dtype=bool),
        "Equatorial": (lat >= -30.0) & (lat <= 30.0),
        "NH mid-lat": (lat > 30.0) & (lat <= 60.0),
        "SH mid-lat": (lat >= -60.0) & (lat < -30.0),
        "South polar": lat < -60.0,
        "North polar": lat > 60.0,
    }


def squeeze_param(state, name):
    return state[f"phase_warp.{name}"].detach().cpu().float().numpy().squeeze()


def parameter_hysteresis_diagnostic(out_dir):
    state = torch.load(str(PHASE_PATH), map_location="cpu")
    lat = latitudes(squeeze_param(state, "w1_o3").shape[0])
    masks = region_masks(lat)
    hyst_rows = {(r["region"], r["env"]): r for r in load_hysteresis_rows()}
    rows = []

    for env in ("U", "V", "S", "T"):
        suffix = UVST_TO_ATTR_SUFFIX[env]
        w_strength = 0.5 * (
            np.abs(squeeze_param(state, f"w1_{suffix}") - 1.0)
            + np.abs(squeeze_param(state, f"w2_{suffix}") - 1.0)
        )
        b_strength = 0.5 * (
            np.abs(squeeze_param(state, f"b1_{suffix}"))
            + np.abs(squeeze_param(state, f"b2_{suffix}"))
        )
        k_strength = 0.5 * (
            np.abs(np.tanh(squeeze_param(state, f"k1_{suffix}")))
            + np.abs(np.tanh(squeeze_param(state, f"k2_{suffix}")))
        )
        phase_strength = b_strength + k_strength

        for region, mask in masks.items():
            if region not in ("Global", "Equatorial", "NH mid-lat", "SH mid-lat"):
                continue
            hyst = hyst_rows.get((region, env), {})
            rows.append(
                {
                    "region": region,
                    "env": env,
                    "loop_area": hyst.get("loop_area", np.nan),
                    "branch_gap": hyst.get("branch_gap", np.nan),
                    "w_strength": float(np.mean(w_strength[mask, :])),
                    "b_strength": float(np.mean(b_strength[mask, :])),
                    "k_strength": float(np.mean(k_strength[mask, :])),
                    "bk_phase_strength": float(np.mean(phase_strength[mask, :])),
                }
            )

    table_path = out_dir / "parameter_hysteresis_alignment.csv"
    with table_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["region", "env", "loop_area", "branch_gap", "w_strength", "b_strength", "k_strength", "bk_phase_strength"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    loop = np.array([r["loop_area"] for r in rows], dtype=np.float64)
    gap = np.array([r["branch_gap"] for r in rows], dtype=np.float64)
    summary = {}
    for param in ("w_strength", "b_strength", "k_strength", "bk_phase_strength"):
        vals = np.array([r[param] for r in rows], dtype=np.float64)
        summary[param] = {
            "pearson_vs_loop_area": corr(vals, loop, "pearson"),
            "spearman_vs_loop_area": corr(vals, loop, "spearman"),
            "pearson_vs_branch_gap": corr(vals, gap, "pearson"),
            "spearman_vs_branch_gap": corr(vals, gap, "spearman"),
        }
    return rows, summary


def collect_predictions(device, test_loader, y_mean, y_std, lat_size, lon_size, active_uvst, horizon):
    def make_model(use_phase_warp, path):
        model = mars.PredRNNv2Forecaster(
            pred_len=horizon,
            lat_size=lat_size,
            lon_size=lon_size,
            active_uvst=active_uvst,
            use_phase_warp=use_phase_warp,
            hidden_dims=[32, 32],
            filter_size=3,
        ).to(device)
        model.load_state_dict(torch.load(str(path), map_location=device))
        model.eval()
        return model

    models = {
        "Raw": make_model(False, RAW_PATH),
        "PhaseWarp": make_model(True, PHASE_PATH),
    }
    preds = {key: [] for key in models}
    with torch.no_grad():
        for xb, lsb, _ in test_loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            for key, model in models.items():
                pred = model(xb, lsb).detach().cpu().numpy().astype(np.float32)
                preds[key].append(pred * (y_std + 1e-6) + y_mean)
    return {key: np.concatenate(values, axis=0).astype(np.float32) for key, values in preds.items()}


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def mae(values):
    return float(np.mean(np.abs(values)))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def error_diagnostics(out_dir, y_true, preds, target_ls_mod, target_time_idx, y_raw):
    errors = {name: pred - y_true for name, pred in preds.items()}
    lat = latitudes(y_true.shape[2])
    masks = region_masks(lat)

    ls_rows = []
    flat_ls = target_ls_mod.reshape(-1)
    for start in range(0, 360, 30):
        end = start + 30
        mask = (flat_ls >= start) & (flat_ls < end)
        if not np.any(mask):
            continue
        row = {"ls_bin": f"{start:03d}-{end:03d}", "n_forecast_steps": int(mask.sum())}
        for name, err in errors.items():
            err_flat = err.reshape(-1, *err.shape[2:])
            row[f"{name}_rmse"] = rmse(err_flat[mask])
            row[f"{name}_mae"] = mae(err_flat[mask])
        row["phase_rmse_improvement"] = row["Raw_rmse"] - row["PhaseWarp_rmse"]
        row["phase_rmse_improvement_pct"] = 100.0 * row["phase_rmse_improvement"] / row["Raw_rmse"]
        ls_rows.append(row)
    write_rows(out_dir / "error_by_ls_bin.csv", ls_rows)

    lat_rows = []
    for region in ("SH mid-lat", "Equatorial", "NH mid-lat", "South polar", "North polar", "Global"):
        mask = masks[region]
        row = {"lat_band": region, "lat_count": int(mask.sum())}
        for name, err in errors.items():
            row[f"{name}_rmse"] = rmse(err[:, :, mask, :])
            row[f"{name}_mae"] = mae(err[:, :, mask, :])
        row["phase_rmse_improvement"] = row["Raw_rmse"] - row["PhaseWarp_rmse"]
        row["phase_rmse_improvement_pct"] = 100.0 * row["phase_rmse_improvement"] / row["Raw_rmse"]
        lat_rows.append(row)
    write_rows(out_dir / "error_by_lat_band.csv", lat_rows)

    daily_change = np.zeros(y_raw.shape[0], dtype=np.float32)
    daily_change[1:] = np.mean(np.abs(np.diff(y_raw, axis=0)), axis=(1, 2))
    change_values = daily_change[target_time_idx.reshape(-1)]
    q25, q75 = np.nanpercentile(change_values, [25, 75])
    regimes = {
        "slow_bottom_quartile": change_values <= q25,
        "middle_50pct": (change_values > q25) & (change_values < q75),
        "rapid_top_quartile": change_values >= q75,
    }
    change_rows = []
    for regime, mask in regimes.items():
        row = {
            "change_regime": regime,
            "n_forecast_steps": int(mask.sum()),
            "mean_abs_o3_change": float(np.mean(change_values[mask])),
        }
        for name, err in errors.items():
            err_flat = err.reshape(-1, *err.shape[2:])
            row[f"{name}_rmse"] = rmse(err_flat[mask])
            row[f"{name}_mae"] = mae(err_flat[mask])
        row["phase_rmse_improvement"] = row["Raw_rmse"] - row["PhaseWarp_rmse"]
        row["phase_rmse_improvement_pct"] = 100.0 * row["phase_rmse_improvement"] / row["Raw_rmse"]
        change_rows.append(row)
    write_rows(out_dir / "error_by_o3_change_regime.csv", change_rows)

    summary = {
        "overall": {
            name: {
                "rmse": rmse(err),
                "mae": mae(err),
            }
            for name, err in errors.items()
        },
        "max_raw_ls_bin": max(ls_rows, key=lambda r: r["Raw_rmse"]),
        "max_phase_gain_ls_bin": max(ls_rows, key=lambda r: r["phase_rmse_improvement"]),
        "max_raw_lat_band": max(lat_rows, key=lambda r: r["Raw_rmse"]),
        "max_phase_gain_lat_band": max(lat_rows, key=lambda r: r["phase_rmse_improvement"]),
        "rapid_vs_slow_raw_rmse_ratio": next(r for r in change_rows if r["change_regime"] == "rapid_top_quartile")["Raw_rmse"]
        / next(r for r in change_rows if r["change_regime"] == "slow_bottom_quartile")["Raw_rmse"],
        "rapid_vs_slow_phase_rmse_ratio": next(r for r in change_rows if r["change_regime"] == "rapid_top_quartile")["PhaseWarp_rmse"]
        / next(r for r in change_rows if r["change_regime"] == "slow_bottom_quartile")["PhaseWarp_rmse"],
        "change_thresholds": {"q25": float(q25), "q75": float(q75)},
    }
    return summary


def harmonic_design(ls_degrees, harmonics=2):
    theta = np.deg2rad(ls_degrees.reshape(-1).astype(np.float64))
    cols = [np.ones_like(theta)]
    for h in range(1, harmonics + 1):
        cols.append(np.sin(h * theta))
        cols.append(np.cos(h * theta))
    return np.stack(cols, axis=1)


def climatology_anomaly_diagnostic(out_dir, y_true, preds, target_ls_mod):
    n_instances = y_true.shape[0] * y_true.shape[1]
    grid_shape = y_true.shape[2:]
    grid_size = grid_shape[0] * grid_shape[1]
    x = harmonic_design(target_ls_mod.reshape(-1), harmonics=2)
    pinv = np.linalg.pinv(x)
    y = y_true.reshape(n_instances, grid_size).astype(np.float64)
    beta_true = pinv @ y
    clim_true = x @ beta_true
    resid_true = y - clim_true
    true_var = float(np.var(y))
    clim_var = float(np.var(clim_true))
    resid_var = float(np.var(resid_true))

    rows = []
    for name, pred in preds.items():
        yp = pred.reshape(n_instances, grid_size).astype(np.float64)
        beta_pred = pinv @ yp
        clim_pred = x @ beta_pred
        resid_pred = yp - clim_pred
        seasonal_err = clim_pred - clim_true
        anomaly_err = resid_pred - resid_true
        total_err = yp - y
        seasonal_mse = float(np.mean(seasonal_err ** 2))
        anomaly_mse = float(np.mean(anomaly_err ** 2))
        cross_mse = float(2.0 * np.mean(seasonal_err * anomaly_err))
        total_mse = float(np.mean(total_err ** 2))
        rows.append(
            {
                "model": name,
                "total_rmse": float(np.sqrt(total_mse)),
                "seasonal_component_rmse": float(np.sqrt(seasonal_mse)),
                "anomaly_component_rmse": float(np.sqrt(anomaly_mse)),
                "mse_cross_term": cross_mse,
                "seasonal_mse_share_of_total_error": seasonal_mse / total_mse,
                "anomaly_mse_share_of_total_error": anomaly_mse / total_mse,
            }
        )
    write_rows(out_dir / "climatology_anomaly_decomposition.csv", rows)
    summary = {
        "harmonics": 2,
        "n_forecast_instances": int(n_instances),
        "grid_size": int(grid_size),
        "true_variance": true_var,
        "true_phase_climatology_variance_fraction": clim_var / true_var,
        "true_residual_variance_fraction": resid_var / true_var,
        "rows": rows,
    }
    return summary


def main():
    out_dir = fresh_output_dir()
    print(f"Output directory: {out_dir}")
    active_uvst = ("U", "V", "S", "T")
    window = 3
    horizon = 7
    batch_size = 4

    print("Loading Mars aligned cube...")
    feature_cubes, y_raw, ls_raw = mars.load_aligned_cube(str(ROOT))
    lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]
    split_time_idx = int(0.8 * y_raw.shape[0])
    sample_count = y_raw.shape[0] - window - horizon + 1
    split_sample_idx = max(0, min(split_time_idx - window - horizon + 1, sample_count))
    test_starts = np.arange(sample_count, dtype=np.int64)[split_sample_idx:]
    target_time_idx = test_starts[:, None] + window + np.arange(horizon, dtype=np.int64)[None, :]
    target_ls_mod = np.mod(ls_raw[target_time_idx], 360.0).astype(np.float32)
    y_true = y_raw[target_time_idx].astype(np.float32)

    train_loader, test_loader, y_mean, y_std, _ = mars.build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=active_uvst,
        window=window,
        horizon=horizon,
        batch_size=batch_size,
    )
    del train_loader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Prediction device: {device}")
    preds = collect_predictions(device, test_loader, y_mean, y_std, lat_size, lon_size, active_uvst, horizon)

    print("Running parameter-hysteresis diagnostic...")
    param_rows, param_summary = parameter_hysteresis_diagnostic(out_dir)

    print("Running error stratification diagnostic...")
    error_summary = error_diagnostics(out_dir, y_true, preds, target_ls_mod, target_time_idx, y_raw)

    print("Running climatology/anomaly diagnostic...")
    decomp_summary = climatology_anomaly_diagnostic(out_dir, y_true, preds, target_ls_mod)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_experiment": str(RUN_DIR),
        "raw_weight": str(RAW_PATH),
        "phasewarp_weight": str(PHASE_PATH),
        "window": window,
        "horizon": horizon,
        "test_samples": int(len(test_starts)),
        "target_instances": int(target_time_idx.size),
        "parameter_hysteresis_summary": param_summary,
        "error_summary": error_summary,
        "climatology_anomaly_summary": decomp_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
