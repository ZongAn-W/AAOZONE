"""Deepen Experiment 1: hysteresis-parameter alignment and causality.

This script upgrades the first diagnostic from coarse region-level correlation
to three stronger checks:

1. Gridpoint-level hysteresis proxies versus learned PhaseWarp parameter maps.
2. Bootstrap/permutation robustness for the parameter-hysteresis alignment.
3. Counterfactual inference: reset w/b/k families at inference time and test
   whether high-hysteresis grid cells are more sensitive.

Outputs are written to a fresh experiments/ directory and no training records
or model weights are modified.
"""

from __future__ import annotations

import csv
import json
import sys
from copy import deepcopy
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
PHASE_PATH = RUN_DIR / "results" / "predrnnv2_phasewarp_o3_uvst.pth"


def fresh_output_dir():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "experiments" / f"experiment1_hysteresis_causality_{stamp}_mars_h7"
    counter = 1
    while out_dir.exists():
        out_dir = ROOT / "experiments" / f"experiment1_hysteresis_causality_{stamp}_mars_h7_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    ranks = np.empty_like(values, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def corr(x, y, method="pearson"):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    if method == "spearman":
        x = rankdata(x)
        y = rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def bootstrap_ci(x, y, method="spearman", n_boot=1000, rng=None):
    rng = np.random.default_rng(42) if rng is None else rng
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 10:
        return [float("nan"), float("nan")]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        vals.append(corr(x[idx], y[idx], method))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def permutation_pvalue_high_low(param, hysteresis, n_perm=2000, rng=None):
    rng = np.random.default_rng(42) if rng is None else rng
    param = np.asarray(param, dtype=np.float64).reshape(-1)
    hysteresis = np.asarray(hysteresis, dtype=np.float64).reshape(-1)
    valid = np.isfinite(param) & np.isfinite(hysteresis)
    param = param[valid]
    hysteresis = hysteresis[valid]
    lo = hysteresis <= np.quantile(hysteresis, 0.25)
    hi = hysteresis >= np.quantile(hysteresis, 0.75)
    observed = float(np.mean(param[hi]) - np.mean(param[lo]))
    extreme = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(param)
        diff = float(np.mean(shuffled[hi]) - np.mean(shuffled[lo]))
        if abs(diff) >= abs(observed):
            extreme += 1
    return observed, float((extreme + 1) / (n_perm + 1))


def squeeze_param(state, name):
    return state[f"phase_warp.{name}"].detach().cpu().float().numpy().squeeze()


def zscore_time(x):
    x = np.asarray(x, dtype=np.float32)
    mean = np.nanmean(x, axis=0, keepdims=True)
    std = np.nanstd(x, axis=0, keepdims=True)
    return (x - mean) / (std + 1e-6)


def compute_grid_hysteresis(feature_cubes, y_raw, ls_raw, active_uvst, train_time_steps):
    theta = np.deg2rad(np.mod(ls_raw[:train_time_steps], 360.0)).astype(np.float32)
    exp_neg = np.exp(-1j * theta).reshape(-1, 1, 1)
    y = zscore_time(y_raw[:train_time_steps])
    y_next = np.concatenate([y[1:], y[:1]], axis=0)
    c_y = np.nanmean(y * exp_neg, axis=0)
    amp_y = np.abs(c_y).astype(np.float32)
    phase_y = np.angle(c_y).astype(np.float32)
    out = {}

    for env in active_uvst:
        x = zscore_time(feature_cubes[env][:train_time_steps])
        x_next = np.concatenate([x[1:], x[:1]], axis=0)
        polygon_area = 0.5 * np.abs(np.nansum(x * y_next - x_next * y, axis=0)).astype(np.float32)
        c_x = np.nanmean(x * exp_neg, axis=0)
        amp_x = np.abs(c_x).astype(np.float32)
        phase_x = np.angle(c_x).astype(np.float32)
        phase_lag = np.angle(np.exp(1j * (phase_y - phase_x))).astype(np.float32)
        harmonic_loop = (amp_y * amp_x * np.abs(np.sin(phase_lag))).astype(np.float32)
        out[env] = {
            "polygon_loop_area": polygon_area,
            "harmonic_loop_proxy": harmonic_loop,
            "abs_phase_lag": np.abs(phase_lag).astype(np.float32),
            "env_seasonal_amp": amp_x,
            "o3_seasonal_amp": amp_y,
        }
    return out


def compute_parameter_maps(state, active_uvst):
    maps = {}
    for env in active_uvst:
        suffix = UVST_TO_ATTR_SUFFIX[env]
        w = 0.5 * (
            np.abs(squeeze_param(state, f"w1_{suffix}") - 1.0)
            + np.abs(squeeze_param(state, f"w2_{suffix}") - 1.0)
        )
        b = 0.5 * (
            np.abs(squeeze_param(state, f"b1_{suffix}"))
            + np.abs(squeeze_param(state, f"b2_{suffix}"))
        )
        k = 0.5 * (
            np.abs(np.tanh(squeeze_param(state, f"k1_{suffix}")))
            + np.abs(np.tanh(squeeze_param(state, f"k2_{suffix}")))
        )
        maps[env] = {
            "w_strength": w.astype(np.float32),
            "b_strength": b.astype(np.float32),
            "k_strength": k.astype(np.float32),
            "bk_phase_strength": (b + k).astype(np.float32),
        }
    return maps


def summarize_grid_alignment(out_dir, hysteresis_maps, parameter_maps, active_uvst):
    rng = np.random.default_rng(2026)
    rows = []
    pooled = {}
    for proxy in ("polygon_loop_area", "harmonic_loop_proxy", "abs_phase_lag"):
        pooled[proxy] = {param: {"h": [], "p": []} for param in ("w_strength", "b_strength", "k_strength", "bk_phase_strength")}

    for env in active_uvst:
        for proxy in ("polygon_loop_area", "harmonic_loop_proxy", "abs_phase_lag"):
            h = hysteresis_maps[env][proxy]
            for param_name, param in parameter_maps[env].items():
                pearson = corr(param, h, "pearson")
                spearman = corr(param, h, "spearman")
                ci = bootstrap_ci(param, h, "spearman", n_boot=1000, rng=rng)
                high_low_diff, p_perm = permutation_pvalue_high_low(param, h, n_perm=2000, rng=rng)
                rows.append(
                    {
                        "env": env,
                        "hysteresis_proxy": proxy,
                        "parameter": param_name,
                        "pearson": pearson,
                        "spearman": spearman,
                        "spearman_ci_low": ci[0],
                        "spearman_ci_high": ci[1],
                        "top25_minus_bottom25_param": high_low_diff,
                        "permutation_p_two_sided": p_perm,
                    }
                )
                pooled[proxy][param_name]["h"].append((h - np.nanmean(h)) / (np.nanstd(h) + 1e-6))
                pooled[proxy][param_name]["p"].append((param - np.nanmean(param)) / (np.nanstd(param) + 1e-6))

    pooled_rows = []
    for proxy, param_dict in pooled.items():
        for param_name, values in param_dict.items():
            h = np.concatenate([item.reshape(-1) for item in values["h"]])
            p = np.concatenate([item.reshape(-1) for item in values["p"]])
            high_low_diff, p_perm = permutation_pvalue_high_low(p, h, n_perm=3000, rng=rng)
            pooled_rows.append(
                {
                    "hysteresis_proxy": proxy,
                    "parameter": param_name,
                    "pearson": corr(p, h, "pearson"),
                    "spearman": corr(p, h, "spearman"),
                    "spearman_ci_low": bootstrap_ci(p, h, "spearman", 1000, rng)[0],
                    "spearman_ci_high": bootstrap_ci(p, h, "spearman", 1000, rng)[1],
                    "top25_minus_bottom25_param_z": high_low_diff,
                    "permutation_p_two_sided": p_perm,
                }
            )

    for path, table in (
        (out_dir / "gridpoint_parameter_hysteresis_by_env.csv", rows),
        (out_dir / "gridpoint_parameter_hysteresis_pooled.csv", pooled_rows),
    ):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            writer.writeheader()
            writer.writerows(table)
    return rows, pooled_rows


def build_hotspot_mask(hysteresis_maps, active_uvst, proxy="harmonic_loop_proxy"):
    fields = []
    for env in active_uvst:
        h = hysteresis_maps[env][proxy]
        fields.append((h - np.nanmean(h)) / (np.nanstd(h) + 1e-6))
    score = np.nanmean(np.stack(fields, axis=0), axis=0)
    high = score >= np.nanquantile(score, 0.75)
    low = score <= np.nanquantile(score, 0.25)
    return score.astype(np.float32), high, low


def perturb_state(base_state, variant, active_uvst):
    state = deepcopy(base_state)
    if variant == "baseline":
        return state
    for env in active_uvst:
        suffix = UVST_TO_ATTR_SUFFIX[env]
        if variant in ("reset_env_w", "reset_env_wbk"):
            state[f"phase_warp.w1_{suffix}"].fill_(1.0)
            state[f"phase_warp.w2_{suffix}"].fill_(1.0)
        if variant in ("zero_env_b", "zero_env_bk", "reset_env_wbk"):
            state[f"phase_warp.b1_{suffix}"].zero_()
            state[f"phase_warp.b2_{suffix}"].zero_()
        if variant in ("zero_env_k", "zero_env_bk", "reset_env_wbk"):
            state[f"phase_warp.k1_{suffix}"].zero_()
            state[f"phase_warp.k2_{suffix}"].zero_()
    if variant == "zero_o3_phase":
        state["phase_warp.w1_o3"].zero_()
        state["phase_warp.b1_o3"].zero_()
        state["phase_warp.k1_o3"].zero_()
    return state


def make_model(device, state, lat_size, lon_size, active_uvst, horizon):
    model = mars.PredRNNv2Forecaster(
        pred_len=horizon,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=active_uvst,
        use_phase_warp=True,
        hidden_dims=[32, 32],
        filter_size=3,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_perturbations(out_dir, base_state, test_loader, y_mean, y_std, high_mask, low_mask, lat_size, lon_size, active_uvst, horizon):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [
        "baseline",
        "reset_env_w",
        "zero_env_b",
        "zero_env_k",
        "zero_env_bk",
        "reset_env_wbk",
        "zero_o3_phase",
    ]
    rows = []
    for variant in variants:
        print(f"Evaluating perturbation: {variant}")
        state = perturb_state(base_state, variant, active_uvst)
        model = make_model(device, state, lat_size, lon_size, active_uvst, horizon)
        sums = {
            "global": {"sse": 0.0, "sae": 0.0, "n": 0},
            "hysteresis_high_top25": {"sse": 0.0, "sae": 0.0, "n": 0},
            "hysteresis_low_bottom25": {"sse": 0.0, "sae": 0.0, "n": 0},
        }
        masks = {
            "global": np.ones((lat_size, lon_size), dtype=bool),
            "hysteresis_high_top25": high_mask,
            "hysteresis_low_bottom25": low_mask,
        }
        with torch.no_grad():
            for xb, lsb, yb in test_loader:
                xb = xb.to(device)
                lsb = lsb.to(device)
                pred = model(xb, lsb).detach().cpu().numpy()
                true = yb.numpy()
                err = (pred - true) * (y_std + 1e-6)
                for name, mask in masks.items():
                    selected = err[:, :, mask]
                    sums[name]["sse"] += float(np.sum(selected.astype(np.float64) ** 2))
                    sums[name]["sae"] += float(np.sum(np.abs(selected)))
                    sums[name]["n"] += int(selected.size)
        for band, vals in sums.items():
            rows.append(
                {
                    "variant": variant,
                    "mask": band,
                    "rmse": float(np.sqrt(vals["sse"] / vals["n"])),
                    "mae": float(vals["sae"] / vals["n"]),
                    "n": vals["n"],
                }
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    baseline = {(r["mask"]): r for r in rows if r["variant"] == "baseline"}
    for row in rows:
        base = baseline[row["mask"]]
        row["delta_rmse_vs_baseline"] = row["rmse"] - base["rmse"]
        row["delta_rmse_pct_vs_baseline"] = 100.0 * row["delta_rmse_vs_baseline"] / base["rmse"]

    path = out_dir / "counterfactual_parameter_family_perturbations.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    out_dir = fresh_output_dir()
    print(f"Output directory: {out_dir}")
    active_uvst = ("U", "V", "S", "T")
    window = 3
    horizon = 7
    batch_size = 4

    print("Loading Mars data...")
    feature_cubes, y_raw, ls_raw = mars.load_aligned_cube(str(ROOT))
    time_steps, lat_size, lon_size = y_raw.shape
    split_time_idx = int(0.8 * time_steps)

    print("Computing gridpoint hysteresis proxies from training period...")
    hysteresis_maps = compute_grid_hysteresis(feature_cubes, y_raw, ls_raw, active_uvst, split_time_idx)
    hotspot_score, high_mask, low_mask = build_hotspot_mask(hysteresis_maps, active_uvst)
    np.savez_compressed(
        out_dir / "gridpoint_hysteresis_hotspot_score.npz",
        hotspot_score=hotspot_score,
        high_mask=high_mask,
        low_mask=low_mask,
    )

    print("Loading PhaseWarp parameters...")
    base_state = torch.load(str(PHASE_PATH), map_location="cpu")
    parameter_maps = compute_parameter_maps(base_state, active_uvst)

    print("Summarizing gridpoint parameter-hysteresis alignment...")
    by_env_rows, pooled_rows = summarize_grid_alignment(out_dir, hysteresis_maps, parameter_maps, active_uvst)

    print("Building test loader...")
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

    print("Running counterfactual parameter-family perturbations...")
    perturb_rows = evaluate_perturbations(
        out_dir,
        base_state,
        test_loader,
        y_mean,
        y_std,
        high_mask,
        low_mask,
        lat_size,
        lon_size,
        active_uvst,
        horizon,
    )

    def select_pooled(proxy, param):
        return next(r for r in pooled_rows if r["hysteresis_proxy"] == proxy and r["parameter"] == param)

    def select_perturb(variant, mask):
        return next(r for r in perturb_rows if r["variant"] == variant and r["mask"] == mask)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_weight": str(PHASE_PATH),
        "hysteresis_source_period": "training split only",
        "window": window,
        "horizon": horizon,
        "grid": [lat_size, lon_size],
        "pooled_alignment_harmonic_loop_proxy": {
            param: select_pooled("harmonic_loop_proxy", param)
            for param in ("w_strength", "b_strength", "k_strength", "bk_phase_strength")
        },
        "counterfactual_key_deltas": {
            "zero_env_b_high": select_perturb("zero_env_b", "hysteresis_high_top25"),
            "zero_env_b_low": select_perturb("zero_env_b", "hysteresis_low_bottom25"),
            "reset_env_w_high": select_perturb("reset_env_w", "hysteresis_high_top25"),
            "reset_env_w_low": select_perturb("reset_env_w", "hysteresis_low_bottom25"),
            "zero_env_k_high": select_perturb("zero_env_k", "hysteresis_high_top25"),
            "zero_env_k_low": select_perturb("zero_env_k", "hysteresis_low_bottom25"),
            "zero_o3_phase_global": select_perturb("zero_o3_phase", "global"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
