"""
Visual diagnostics for Mars-vs-Earth ozone phase dominance.

The script makes four figures:
1. Phase-folded ozone anomaly curves.
2. Phase-only harmonic R2 maps plus R2 histograms.
3. Residual standard-deviation maps after removing the phase-only fit.
4. A compact summary comparing phase-only diagnostics and PhaseWarp gains.

It uses the local OpenMars ozone NetCDF files and the prepared MERRA-2 NPZ file.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np


MARS_COLOR = "#b24a3a"
EARTH_COLOR = "#246b8f"
GRID_COLOR = "#d7dde2"


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Make Mars/Earth phase-dominance ozone figures.")
    parser.add_argument("--repo-root", default=str(repo_root))
    parser.add_argument("--mars-openmars-dir", default=str(repo_root / "Dataset" / "OpenMars"))
    parser.add_argument(
        "--earth-prepared",
        default=str(
            repo_root
            / "Dataset"
            / "MERRA2"
            / "processed"
            / "merra2_models_train_daily_8to2_train_full2020.npz"
        ),
    )
    parser.add_argument("--output-dir", default=str(repo_root / "figures" / "phase_dominance"))
    parser.add_argument("--phase-bins", type=int, default=36)
    parser.add_argument("--harmonics", type=int, default=2)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_nc_array(dataset: nc.Dataset, name: str) -> np.ndarray:
    arr = dataset.variables[name][:]
    if np.ma.isMaskedArray(arr):
        arr = arr.filled(np.nan)
    return np.asarray(arr)


def clean_field(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    bad = ~np.isfinite(x) | (np.abs(x) > 1e10)
    if np.any(bad):
        x = x.copy()
        x[bad] = np.nan
    return x


def natural_sort_key(text: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", text)]


def load_mars_openmars(openmars_dir: Path) -> dict[str, object]:
    files = sorted(openmars_dir.glob("*.nc"), key=lambda p: natural_sort_key(p.name))
    if not files:
        raise FileNotFoundError(f"No OpenMars .nc files found in {openmars_dir}")

    o3_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []
    cycle_parts: list[np.ndarray] = []
    lat = None
    lon = None

    for file_path in files:
        with nc.Dataset(str(file_path)) as ds:
            o3_parts.append(clean_field(read_nc_array(ds, "o3col")))
            phase_name = "Ls" if "Ls" in ds.variables else "ls"
            phase_parts.append(read_nc_array(ds, phase_name).astype(np.float32))
            if "MY" in ds.variables:
                cycle_parts.append(read_nc_array(ds, "MY").astype(np.int32))
            else:
                cycle_parts.append(np.zeros(len(phase_parts[-1]), dtype=np.int32))
            if lat is None:
                lat = read_nc_array(ds, "lat").astype(np.float32)
            if lon is None:
                lon = read_nc_array(ds, "lon").astype(np.float32)

    o3 = np.concatenate(o3_parts, axis=0)
    phase = np.concatenate(phase_parts, axis=0) % 360.0
    cycle = np.concatenate(cycle_parts, axis=0)

    order = np.argsort((cycle.astype(np.float64) - np.nanmin(cycle)) * 360.0 + phase.astype(np.float64))
    o3 = o3[order]
    phase = phase[order]
    cycle = cycle[order]

    return {
        "name": "Mars",
        "phase_label": "Solar longitude Ls (deg)",
        "cycle_label": "MY",
        "o3": o3,
        "phase": phase,
        "cycle": cycle,
        "lat": np.asarray(lat, dtype=np.float32),
        "lon": np.asarray(lon, dtype=np.float32),
        "color": MARS_COLOR,
    }


def load_earth_merra(prepared_path: Path) -> dict[str, object]:
    if not prepared_path.exists():
        raise FileNotFoundError(f"MERRA-2 prepared file not found: {prepared_path}")
    with np.load(prepared_path, allow_pickle=False) as data:
        o3 = clean_field(data["O3"])
        phase = np.asarray(data["season_phase"], dtype=np.float32) % 360.0
        lat = np.asarray(data["lat"], dtype=np.float32)
        lon = np.asarray(data["lon"], dtype=np.float32)
        time_iso = np.asarray(data["time_iso"]).astype(str)

    years = np.asarray([int(item[:4]) for item in time_iso], dtype=np.int32)
    return {
        "name": "Earth",
        "phase_label": "Annual phase (deg)",
        "cycle_label": "Year",
        "o3": o3,
        "phase": phase,
        "cycle": years,
        "lat": lat,
        "lon": lon,
        "time_iso": time_iso,
        "color": EARTH_COLOR,
    }


def area_weighted_mean(field: np.ndarray, lat: np.ndarray) -> np.ndarray:
    weights = np.cos(np.deg2rad(lat)).astype(np.float64)
    weights = np.clip(weights, 0.0, None)[:, None]
    valid = np.isfinite(field)
    weighted = np.where(valid, field, 0.0) * weights[None, :, :]
    denom = np.sum(valid * weights[None, :, :], axis=(1, 2))
    denom = np.where(denom <= 0.0, np.nan, denom)
    return np.sum(weighted, axis=(1, 2)) / denom


def phase_design_matrix(phase_deg: np.ndarray, harmonics: int) -> np.ndarray:
    radians = np.deg2rad(phase_deg.astype(np.float64) % 360.0)
    cols = [np.ones_like(radians)]
    for k in range(1, harmonics + 1):
        cols.append(np.sin(k * radians))
        cols.append(np.cos(k * radians))
    return np.stack(cols, axis=1)


def compute_phase_fit(dataset: dict[str, object], harmonics: int) -> dict[str, np.ndarray | float]:
    o3 = np.asarray(dataset["o3"], dtype=np.float64)
    phase = np.asarray(dataset["phase"], dtype=np.float64)
    time_steps, lat_size, lon_size = o3.shape
    y = o3.reshape(time_steps, lat_size * lon_size)

    col_mean = np.nanmean(y, axis=0)
    global_mean = np.nanmean(y)
    col_mean = np.where(np.isfinite(col_mean), col_mean, global_mean)
    y_filled = np.where(np.isfinite(y), y, col_mean[None, :])

    x = phase_design_matrix(phase, harmonics)
    beta, *_ = np.linalg.lstsq(x, y_filled, rcond=None)
    pred = x @ beta
    residual = y_filled - pred

    ss_res = np.sum(residual**2, axis=0)
    ss_tot = np.sum((y_filled - col_mean[None, :]) ** 2, axis=0)
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    r2 = np.clip(r2, -1.0, 1.0)

    total_std = np.std(y_filled, axis=0)
    resid_std = np.std(residual, axis=0)
    resid_fraction = resid_std / (total_std + 1e-12)

    return {
        "r2": r2.reshape(lat_size, lon_size),
        "resid_fraction": resid_fraction.reshape(lat_size, lon_size),
        "residual": residual.reshape(time_steps, lat_size, lon_size),
        "median_r2": float(np.nanmedian(r2)),
        "mean_r2": float(np.nanmean(r2)),
        "median_resid_fraction": float(np.nanmedian(resid_fraction)),
        "mean_resid_fraction": float(np.nanmean(resid_fraction)),
    }


def binned_cycle_curves(dataset: dict[str, object], bins: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    phase = np.asarray(dataset["phase"], dtype=np.float64) % 360.0
    cycle = np.asarray(dataset["cycle"])
    mean_o3 = area_weighted_mean(np.asarray(dataset["o3"], dtype=np.float64), np.asarray(dataset["lat"]))
    mean_o3 = (mean_o3 - np.nanmean(mean_o3)) / (np.nanstd(mean_o3) + 1e-12)

    edges = np.linspace(0.0, 360.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    curves: dict[int, np.ndarray] = {}

    for item in sorted(np.unique(cycle)):
        mask = cycle == item
        if np.count_nonzero(mask) < 3:
            continue
        y = np.full(bins, np.nan, dtype=np.float64)
        for idx in range(bins):
            in_bin = mask & (phase >= edges[idx]) & (phase < edges[idx + 1])
            if np.any(in_bin):
                y[idx] = np.nanmean(mean_o3[in_bin])
        curves[int(item)] = y
    return centers, curves


def imshow_map(ax: plt.Axes, values: np.ndarray, lat: np.ndarray, lon: np.ndarray, **kwargs):
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    data = values
    if lat[0] > lat[-1]:
        data = data[::-1, :]
        lat = lat[::-1]
    extent = [float(np.nanmin(lon)), float(np.nanmax(lon)), float(np.nanmin(lat)), float(np.nanmax(lat))]
    return ax.imshow(data, origin="lower", aspect="auto", extent=extent, **kwargs)


def format_axes(ax: plt.Axes) -> None:
    ax.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#aab2bd")


def plot_phase_curves(mars: dict[str, object], earth: dict[str, object], out_path: Path, bins: int, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for ax, dataset in zip(axes, [mars, earth]):
        centers, curves = binned_cycle_curves(dataset, bins)
        base_color = str(dataset["color"])
        for idx, (cycle, values) in enumerate(curves.items()):
            valid_count = np.count_nonzero(np.isfinite(values))
            line_style = "-" if valid_count > 0.7 * bins else "--"
            alpha = 0.92 if line_style == "-" else 0.65
            ax.plot(
                centers,
                values,
                line_style,
                color=base_color,
                alpha=alpha,
                linewidth=2.0 if idx == 0 else 1.5,
                label=f"{dataset['cycle_label']} {cycle}",
            )
        ax.axhline(0.0, color="#7f8790", linewidth=0.8)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel(str(dataset["phase_label"]), fontsize=9)
        ax.set_title(f"{dataset['name']}: phase-folded ozone anomaly", fontsize=10, weight="bold")
        ax.legend(frameon=False, fontsize=7, loc="best")
        format_axes(ax)
    axes[0].set_ylabel("Area-mean ozone anomaly (z-score)", fontsize=9)
    fig.suptitle("Do ozone fields repeat at the same planetary phase?", fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_r2_maps_hist(
    mars: dict[str, object],
    earth: dict[str, object],
    mars_fit: dict[str, object],
    earth_fit: dict[str, object],
    out_path: Path,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(10.5, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.72], hspace=0.38, wspace=0.22)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

    for ax, dataset, fit in zip(axes, [mars, earth], [mars_fit, earth_fit]):
        im = imshow_map(
            ax,
            np.asarray(fit["r2"]),
            np.asarray(dataset["lat"]),
            np.asarray(dataset["lon"]),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(
            f"{dataset['name']} phase-only R2\nmedian={fit['median_r2']:.3f}",
            fontsize=10,
            weight="bold",
        )
        ax.set_xlabel("Longitude", fontsize=9)
        ax.set_ylabel("Latitude", fontsize=9)
        format_axes(ax)
    cbar = fig.colorbar(im, ax=axes, shrink=0.78, pad=0.02)
    cbar.set_label("Phase-only R2", fontsize=9)

    ax_hist = fig.add_subplot(gs[1, :])
    bins = np.linspace(0.0, 1.0, 41)
    for dataset, fit in [(mars, mars_fit), (earth, earth_fit)]:
        r2 = np.asarray(fit["r2"]).reshape(-1)
        r2 = r2[np.isfinite(r2)]
        ax_hist.hist(
            np.clip(r2, 0.0, 1.0),
            bins=bins,
            density=True,
            alpha=0.48,
            color=str(dataset["color"]),
            label=f"{dataset['name']} median {np.nanmedian(r2):.3f}",
        )
    ax_hist.set_xlabel("Grid-cell phase-only R2", fontsize=9)
    ax_hist.set_ylabel("Density", fontsize=9)
    ax_hist.set_title("Distribution of how much ozone variance phase alone explains", fontsize=10, weight="bold")
    ax_hist.legend(frameon=False, fontsize=8)
    format_axes(ax_hist)

    fig.suptitle("Spatial evidence for phase-dominated ozone variability", fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_residual_maps(
    mars: dict[str, object],
    earth: dict[str, object],
    mars_fit: dict[str, object],
    earth_fit: dict[str, object],
    out_path: Path,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(10.8, 4.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.04], wspace=0.22)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    vmax = float(
        np.nanpercentile(
            np.concatenate(
                [
                    np.asarray(mars_fit["resid_fraction"]).reshape(-1),
                    np.asarray(earth_fit["resid_fraction"]).reshape(-1),
                ]
            ),
            95,
        )
    )
    vmax = min(max(vmax, 0.35), 1.15)

    for ax, dataset, fit in zip(axes, [mars, earth], [mars_fit, earth_fit]):
        im = imshow_map(
            ax,
            np.asarray(fit["resid_fraction"]),
            np.asarray(dataset["lat"]),
            np.asarray(dataset["lon"]),
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
        )
        ax.set_title(
            f"{dataset['name']}: residual std / total std\nmedian={fit['median_resid_fraction']:.3f}",
            fontsize=10,
            weight="bold",
        )
        ax.set_xlabel("Longitude", fontsize=9)
        ax.set_ylabel("Latitude", fontsize=9)
        format_axes(ax)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Residual fraction after phase-only fit", fontsize=9)
    fig.suptitle("What remains after removing the seasonal phase signal?", fontsize=12, weight="bold")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def parse_mars_phasewarp_metrics(repo_root: Path) -> dict[str, float] | None:
    summary_path = repo_root / "modules_missing"
    candidates = [
        repo_root / "模块消融实验" / "训练结果" / "predrnnv2_phasewarp_module_ablation_summary.txt",
        repo_root / "同类型模块横向对比实验" / "frontend_comparison" / "results" / "frontend_comparison_mars_o3_uvst.tsv",
    ]

    for path in candidates:
        if not path.exists():
            continue
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=delimiter))
        if not rows:
            continue

        if "variant" in rows[0]:
            raw = next((row for row in rows if row.get("variant") == "raw"), None)
            phase = next((row for row in rows if row.get("variant") == "phasewarp_full"), None)
            if raw and phase:
                raw_rmse = float(raw["rmse"])
                phase_rmse = float(phase["rmse"])
                return {
                    "raw_rmse": raw_rmse,
                    "phase_rmse": phase_rmse,
                    "rmse_improve_pct": 100.0 * (raw_rmse - phase_rmse) / raw_rmse,
                    "r2_gain": float(phase["r2"]) - float(raw["r2"]),
                }

        if "frontend" in rows[0]:
            raw = next((row for row in rows if row.get("frontend") == "raw"), None)
            phase = next((row for row in rows if row.get("frontend") == "phasewarp"), None)
            if raw and phase:
                raw_rmse = float(raw["rmse"])
                phase_rmse = float(phase["rmse"])
                return {
                    "raw_rmse": raw_rmse,
                    "phase_rmse": phase_rmse,
                    "rmse_improve_pct": 100.0 * (raw_rmse - phase_rmse) / raw_rmse,
                    "r2_gain": float(phase["r2"]) - float(raw["r2"]),
                }

    _ = summary_path
    return None


def infer_hidden_dims(state: dict[str, object]) -> list[int]:
    dims: list[tuple[int, int]] = []
    for key, value in state.items():
        if not key.endswith(".conv_h.weight"):
            continue
        parts = key.split(".")
        if len(parts) >= 3 and parts[0] == "cells":
            layer_idx = int(parts[1])
            hidden_dim = int(value.shape[0] // 4)
            dims.append((layer_idx, hidden_dim))
    return [dim for _, dim in sorted(dims)] or [16, 16]


def try_evaluate_earth_phasewarp_metrics(repo_root: Path, prepared_path: Path) -> dict[str, float] | None:
    try:
        import torch

        results_dir = repo_root / "models" / "earth_merra2" / "results"
        raw_path = results_dir / "predrnnv2_raw_merra2_o3_uvst.pth"
        phase_path = results_dir / "predrnnv2_phasewarp_merra2_o3_uvst.pth"
        if not raw_path.exists() or not phase_path.exists():
            return None

        model_dir = next((repo_root / "models").rglob("predrnnv2_merra2_phasewarp_train.py")).parent
        sys.path.insert(0, str(model_dir))

        merra_spec = importlib.util.spec_from_file_location(
            "merra_train_for_phase_dominance",
            model_dir / "predrnnv2_merra2_phasewarp_train.py",
        )
        compare_spec = importlib.util.spec_from_file_location(
            "phase_compare_for_phase_dominance",
            model_dir / "predrnnv2_phasewarp_compare.py",
        )
        if merra_spec is None or merra_spec.loader is None or compare_spec is None or compare_spec.loader is None:
            return None
        merra = importlib.util.module_from_spec(merra_spec)
        merra_spec.loader.exec_module(merra)
        compare = importlib.util.module_from_spec(compare_spec)
        compare_spec.loader.exec_module(compare)

        from phase_warp_frontend import normalize_active_uvst

        dataset = merra.load_prepared_npz(str(prepared_path))
        active_uvst = normalize_active_uvst("UVST")
        window = 3
        horizon = 3
        batch_size = 4
        train_loader, test_loader, y_mean, y_std, _ = compare.build_grid_dataloaders(
            feature_cubes=dataset["feature_cubes"],
            y_raw=dataset["y_raw"],
            ls_raw=dataset["phase"],
            active_uvst=active_uvst,
            window=window,
            horizon=horizon,
            batch_size=batch_size,
        )
        _ = train_loader
        lat_size, lon_size = dataset["y_raw"].shape[1], dataset["y_raw"].shape[2]
        device = torch.device("cpu")

        def eval_one(path: Path, use_phase: bool) -> dict[str, float]:
            state = torch.load(str(path), map_location=device)
            hidden_dims = infer_hidden_dims(state)
            filter_size = int(state["cells.0.conv_h.weight"].shape[-1])
            model = compare.PredRNNv2Forecaster(
                pred_len=horizon,
                lat_size=lat_size,
                lon_size=lon_size,
                active_uvst=active_uvst,
                use_phase_warp=use_phase,
                hidden_dims=hidden_dims,
                filter_size=filter_size,
            ).to(device)
            model.load_state_dict(state)
            return compare.evaluate_metrics(model, test_loader, device, y_std, y_mean)

        raw = eval_one(raw_path, False)
        phase = eval_one(phase_path, True)
        return {
            "raw_rmse": raw["rmse"],
            "phase_rmse": phase["rmse"],
            "rmse_improve_pct": 100.0 * (raw["rmse"] - phase["rmse"]) / raw["rmse"],
            "r2_gain": phase["r2"] - raw["r2"],
        }
    except Exception as exc:  # noqa: BLE001 - optional diagnostic path.
        print(f"Warning: could not evaluate Earth saved weights: {exc}")
        return None


def plot_summary(
    mars_fit: dict[str, object],
    earth_fit: dict[str, object],
    mars_metrics: dict[str, float] | None,
    earth_metrics: dict[str, float] | None,
    out_path: Path,
    dpi: int,
) -> None:
    labels = ["Mars", "Earth"]
    colors = [MARS_COLOR, EARTH_COLOR]
    phase_r2 = [100.0 * float(mars_fit["median_r2"]), 100.0 * float(earth_fit["median_r2"])]
    resid = [
        100.0 * float(mars_fit["median_resid_fraction"]),
        100.0 * float(earth_fit["median_resid_fraction"]),
    ]
    improvement = [
        float(mars_metrics["rmse_improve_pct"]) if mars_metrics else np.nan,
        float(earth_metrics["rmse_improve_pct"]) if earth_metrics else np.nan,
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7))
    bar_data = [
        ("Median phase-only R2", phase_r2, "%", True),
        ("Median residual std\n after phase removal", resid, "% of total", False),
        ("PhaseWarp RMSE improvement", improvement, "%", True),
    ]

    for ax, (title, values, suffix, higher_better) in zip(axes, bar_data):
        ax.bar(labels, values, color=colors, width=0.58)
        finite_vals = [v for v in values if np.isfinite(v)]
        ymax = max(finite_vals) * 1.25 if finite_vals else 1.0
        if title.startswith("PhaseWarp"):
            ymax = max(5.0, ymax)
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set_ylabel(suffix, fontsize=9)
        for idx, value in enumerate(values):
            text = "n/a" if not np.isfinite(value) else f"{value:.1f}"
            ax.text(idx, 0 if not np.isfinite(value) else value + ymax * 0.03, text, ha="center", fontsize=9)
        if not higher_better:
            ax.text(0.5, 0.92, "lower is better", ha="center", transform=ax.transAxes, fontsize=8, color="#56616d")
        format_axes(ax)

    fig.suptitle("Why the same phase front-end helps Mars more than Earth", fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def write_diagnostics(
    out_path: Path,
    mars: dict[str, object],
    earth: dict[str, object],
    mars_fit: dict[str, object],
    earth_fit: dict[str, object],
    mars_metrics: dict[str, float] | None,
    earth_metrics: dict[str, float] | None,
    harmonics: int,
) -> None:
    payload = {
        "harmonics": harmonics,
        "mars": {
            "time_steps": int(np.asarray(mars["o3"]).shape[0]),
            "grid": [int(np.asarray(mars["o3"]).shape[1]), int(np.asarray(mars["o3"]).shape[2])],
            "cycles": [int(x) for x in sorted(np.unique(np.asarray(mars["cycle"])))],
            "median_phase_only_r2": float(mars_fit["median_r2"]),
            "mean_phase_only_r2": float(mars_fit["mean_r2"]),
            "median_residual_fraction": float(mars_fit["median_resid_fraction"]),
            "phasewarp_metrics": mars_metrics,
        },
        "earth": {
            "time_steps": int(np.asarray(earth["o3"]).shape[0]),
            "grid": [int(np.asarray(earth["o3"]).shape[1]), int(np.asarray(earth["o3"]).shape[2])],
            "cycles": [int(x) for x in sorted(np.unique(np.asarray(earth["cycle"])))],
            "median_phase_only_r2": float(earth_fit["median_r2"]),
            "mean_phase_only_r2": float(earth_fit["mean_r2"]),
            "median_residual_fraction": float(earth_fit["median_resid_fraction"]),
            "phasewarp_metrics": earth_metrics,
        },
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mars = load_mars_openmars(Path(args.mars_openmars_dir))
    earth = load_earth_merra(Path(args.earth_prepared))
    mars_fit = compute_phase_fit(mars, args.harmonics)
    earth_fit = compute_phase_fit(earth, args.harmonics)

    mars_metrics = parse_mars_phasewarp_metrics(repo_root)
    earth_metrics = try_evaluate_earth_phasewarp_metrics(repo_root, Path(args.earth_prepared))

    plot_phase_curves(
        mars,
        earth,
        out_dir / "01_phase_folded_ozone_curves.png",
        args.phase_bins,
        args.dpi,
    )
    plot_r2_maps_hist(
        mars,
        earth,
        mars_fit,
        earth_fit,
        out_dir / "02_phase_only_r2_maps_hist.png",
        args.dpi,
    )
    plot_residual_maps(
        mars,
        earth,
        mars_fit,
        earth_fit,
        out_dir / "03_phase_removed_residual_maps.png",
        args.dpi,
    )
    plot_summary(
        mars_fit,
        earth_fit,
        mars_metrics,
        earth_metrics,
        out_dir / "04_phase_dominance_summary.png",
        args.dpi,
    )
    write_diagnostics(
        out_dir / "phase_dominance_diagnostics.json",
        mars,
        earth,
        mars_fit,
        earth_fit,
        mars_metrics,
        earth_metrics,
        args.harmonics,
    )

    print(f"Saved figures to: {out_dir}")
    print(f"Mars median phase-only R2 : {mars_fit['median_r2']:.4f}")
    print(f"Earth median phase-only R2: {earth_fit['median_r2']:.4f}")
    if mars_metrics:
        print(f"Mars PhaseWarp RMSE improvement : {mars_metrics['rmse_improve_pct']:.2f}%")
    if earth_metrics:
        print(f"Earth PhaseWarp RMSE improvement: {earth_metrics['rmse_improve_pct']:.2f}%")


if __name__ == "__main__":
    main()
