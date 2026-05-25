# -*- coding: utf-8 -*-
"""Export a full-season Ls-latitude error-reduction heatmap from temporal CV.

This uses the five saved chronological-block CV pairs:
  models/训练结果/predrnnv2_temporalcv_fold{0..4}_{raw,phasewarp}.pth

For each fold's held-out block, it computes
  |Raw - Truth| - |PhaseWarp - Truth|
then averages over longitude, prediction horizon, and all samples falling into
the same solar-longitude bin. Positive values mean PhaseWarp is better.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "训练模型"
RESULT_DIR = ROOT / "models" / "训练结果"
FIGURE_DIR = ROOT / "figures"

OUT_NPZ = RESULT_DIR / "predrnnv2_temporalcv_ls_lat_error_heatmap.npz"
OUT_FIG = FIGURE_DIR / "predrnnv2_temporalcv_ls_lat_error_improvement_heatmap.png"

ACTIVE_UVST = ("U", "V", "S", "T")
NUM_FOLDS = 5
WINDOW = 3
HORIZON = 3
BATCH_SIZE = 16
LS_BIN_WIDTH = 5.0


def load_temporal_module():
    sys.path.insert(0, str(MODEL_DIR))
    module_path = MODEL_DIR / "predrnnv2_temporal_cv.py"
    spec = importlib.util.spec_from_file_location("predrnnv2_temporal_cv_for_heatmap", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_latitudes() -> np.ndarray:
    import netCDF4 as nc

    files = sorted((ROOT / "Dataset" / "OpenMars").glob("*.nc"))
    if not files:
        raise FileNotFoundError("No OpenMars .nc files found.")
    with nc.Dataset(files[0]) as ds:
        for name in ("lat", "latitude", "LAT"):
            if name in ds.variables:
                return np.asarray(ds.variables[name][:], dtype=np.float32)
    raise KeyError("Could not find latitude variable in OpenMars file.")


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(len(centers) + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


def build_model(module, use_phase_warp: bool, lat_size: int, lon_size: int):
    return module.PredRNNv2Forecaster(
        pred_len=HORIZON,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=ACTIVE_UVST,
        use_phase_warp=use_phase_warp,
        hidden_dims=[32, 32],
        filter_size=3,
    )


def fold_target_ls(ls_raw: np.ndarray, test_start: int, test_end: int) -> np.ndarray:
    starts = np.arange(test_start, test_end - WINDOW - HORIZON + 1)
    return np.stack([ls_raw[start + WINDOW : start + WINDOW + HORIZON] for start in starts]).astype(np.float32)


def accumulate_fold(
    fold_idx: int,
    module,
    feature_cubes,
    y_raw,
    ls_raw,
    lat_order: np.ndarray,
    ls_edges: np.ndarray,
    heatmap_sum: np.ndarray,
    heatmap_count: np.ndarray,
    bin_counts: np.ndarray,
    device: torch.device,
) -> None:
    total_steps = y_raw.shape[0]
    fold_size = total_steps // NUM_FOLDS
    test_start = fold_idx * fold_size
    test_end = min((fold_idx + 1) * fold_size, total_steps)

    _, test_loader, fold_info = module.build_fold_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=ACTIVE_UVST,
        test_start=test_start,
        test_end=test_end,
        window=WINDOW,
        horizon=HORIZON,
        batch_size=BATCH_SIZE,
    )

    raw_weight = RESULT_DIR / f"predrnnv2_temporalcv_fold{fold_idx}_raw.pth"
    phase_weight = RESULT_DIR / f"predrnnv2_temporalcv_fold{fold_idx}_phasewarp.pth"
    if not raw_weight.exists() or not phase_weight.exists():
        raise FileNotFoundError(f"Missing fold weights: {raw_weight} or {phase_weight}")

    raw_model = build_model(module, False, y_raw.shape[1], y_raw.shape[2]).to(device)
    phase_model = build_model(module, True, y_raw.shape[1], y_raw.shape[2]).to(device)
    raw_model.load_state_dict(torch.load(raw_weight, map_location=device))
    phase_model.load_state_dict(torch.load(phase_weight, map_location=device))
    raw_model.eval()
    phase_model.eval()

    target_ls_all = fold_target_ls(ls_raw, test_start, test_end)
    scale = fold_info["y_std"] + 1e-6
    sample_offset = 0

    with torch.no_grad():
        for xb, lsb, yb in test_loader:
            batch_size = xb.shape[0]
            xb = xb.to(device)
            lsb = lsb.to(device)
            raw_pred = raw_model(xb, lsb).cpu().numpy() * scale + fold_info["y_mean"]
            phase_pred = phase_model(xb, lsb).cpu().numpy() * scale + fold_info["y_mean"]
            truth = yb.numpy() * scale + fold_info["y_mean"]

            # [B,H,lat,lon] -> [B,H,lat] sorted by latitude.
            reduction_lat = (np.abs(raw_pred - truth) - np.abs(phase_pred - truth)).mean(axis=-1)
            reduction_lat = reduction_lat[:, :, lat_order]
            target_ls = np.mod(target_ls_all[sample_offset : sample_offset + batch_size], 360.0)
            sample_offset += batch_size

            flat_ls = target_ls.reshape(-1)
            flat_reduction = reduction_lat.reshape(-1, reduction_lat.shape[-1])
            bin_indices = np.digitize(flat_ls, ls_edges, right=False) - 1
            bin_indices = np.clip(bin_indices, 0, len(bin_counts) - 1)

            for bin_idx in np.unique(bin_indices):
                mask = bin_indices == bin_idx
                heatmap_sum[:, bin_idx] += flat_reduction[mask].sum(axis=0)
                heatmap_count[:, bin_idx] += int(mask.sum())
                bin_counts[bin_idx] += int(mask.sum())

    print(f"Fold {fold_idx}: test [{test_start}:{test_end}], samples={len(target_ls_all)}")


def compute_or_load_heatmap():
    if OUT_NPZ.exists():
        data = np.load(OUT_NPZ)
        return {key: data[key] for key in data.files}

    module = load_temporal_module()
    feature_cubes, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    lat = read_latitudes()
    lat_order = np.argsort(lat)
    lat_sorted = lat[lat_order]

    ls_edges = np.arange(0.0, 360.0 + LS_BIN_WIDTH, LS_BIN_WIDTH, dtype=np.float32)
    ls_centers = 0.5 * (ls_edges[:-1] + ls_edges[1:])
    heatmap_sum = np.zeros((len(lat_sorted), len(ls_centers)), dtype=np.float64)
    heatmap_count = np.zeros_like(heatmap_sum)
    bin_counts = np.zeros(len(ls_centers), dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold_idx in range(NUM_FOLDS):
        accumulate_fold(
            fold_idx=fold_idx,
            module=module,
            feature_cubes=feature_cubes,
            y_raw=y_raw,
            ls_raw=ls_raw,
            lat_order=lat_order,
            ls_edges=ls_edges,
            heatmap_sum=heatmap_sum,
            heatmap_count=heatmap_count,
            bin_counts=bin_counts,
            device=device,
        )

    heatmap = np.full_like(heatmap_sum, np.nan, dtype=np.float32)
    valid = heatmap_count > 0
    heatmap[valid] = (heatmap_sum[valid] / heatmap_count[valid]).astype(np.float32)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        heatmap=heatmap,
        lat=lat_sorted,
        ls_edges=ls_edges,
        ls_centers=ls_centers,
        bin_counts=bin_counts,
        ls_bin_width=np.asarray(LS_BIN_WIDTH, dtype=np.float32),
    )
    return {
        "heatmap": heatmap,
        "lat": lat_sorted,
        "ls_edges": ls_edges,
        "ls_centers": ls_centers,
        "bin_counts": bin_counts,
    }


def plot_heatmap() -> None:
    data = compute_or_load_heatmap()
    heatmap = data["heatmap"]
    lat = data["lat"]
    lat_edges = centers_to_edges(lat)
    ls_edges = data["ls_edges"]
    ls_centers = data["ls_centers"]
    bin_counts = data["bin_counts"]

    limit = float(np.nanpercentile(np.abs(heatmap), 98))
    limit = max(limit, 0.2)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
        }
    )

    fig = plt.figure(figsize=(9.1, 4.9))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 0.035],
        height_ratios=[0.18, 1.0],
        left=0.08,
        right=0.91,
        top=0.89,
        bottom=0.15,
        hspace=0.08,
        wspace=0.045,
    )
    ax_count = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])
    cax = fig.add_subplot(grid[1, 1])

    mesh = ax.pcolormesh(ls_edges, lat_edges, heatmap, cmap="RdBu", norm=norm, shading="auto")
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label("Absolute error reduction\nRaw - PhaseWarp", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8, length=2.5)
    cbar.ax.text(1.65, 1.01, "PhaseWarp better", transform=cbar.ax.transAxes, fontsize=7, ha="left", va="bottom")
    cbar.ax.text(1.65, -0.01, "Raw better", transform=cbar.ax.transAxes, fontsize=7, ha="left", va="top")

    ax.axhline(0, color="black", linewidth=0.7, alpha=0.55)
    for x in (90, 180, 270):
        ax.axvline(x, color="black", linewidth=0.55, alpha=0.30)
    ax.set_xlim(0, 360)
    ax.set_ylim(float(lat_edges.min()), float(lat_edges.max()))
    ax.set_xlabel("Solar longitude Ls (deg)", fontsize=9.5)
    ax.set_ylabel("Latitude (deg)", fontsize=9.5)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.tick_params(axis="both", labelsize=8.5, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax_count.bar(ls_centers, bin_counts, width=LS_BIN_WIDTH * 0.88, color="#516f9b", alpha=0.78, linewidth=0)
    ax_count.set_xlim(0, 360)
    ax_count.set_ylabel("N", fontsize=8.5)
    ax_count.set_xticks([])
    ax_count.tick_params(axis="y", labelsize=7.5, length=2.5)
    for spine in ax_count.spines.values():
        spine.set_linewidth(0.7)
    ax_count.spines["top"].set_visible(False)
    ax_count.spines["right"].set_visible(False)

    fig.suptitle("Season-latitude structure of PhaseWarp error reduction", fontsize=13.2, fontweight="bold", y=0.975)
    fig.text(
        0.08,
        0.055,
        "Values are averaged over longitude and prediction horizon using five chronological-block held-out folds.",
        fontsize=8.2,
        color="#333333",
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"Saved figure: {OUT_FIG}")
    print(f"Saved cache : {OUT_NPZ}")
    print(f"Heatmap range: [{np.nanmin(heatmap):.4f}, {np.nanmax(heatmap):.4f}], color limit ±{limit:.4f}")


def main() -> None:
    plot_heatmap()


if __name__ == "__main__":
    main()
