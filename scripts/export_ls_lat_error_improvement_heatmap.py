# -*- coding: utf-8 -*-
"""Export an Ls-latitude heatmap of PhaseWarp error reduction.

The figure visualizes

    mean_lon,horizon(|Raw - Truth| - |PhaseWarp - Truth|)

after binning samples by target solar longitude and latitude. Positive values
mean PhaseWarp reduces absolute error relative to Raw; negative values mark
season-latitude regions where PhaseWarp is worse.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "训练模型"
RESULT_DIR = ROOT / "模型消融实验" / "训练结果"
FIGURE_DIR = ROOT / "figures"

RAW_WEIGHT = RESULT_DIR / "predrnnv2_raw.pth"
PHASE_WEIGHT = RESULT_DIR / "predrnnv2_phasewarp.pth"
OUT_NPZ = RESULT_DIR / "predrnnv2_ls_lat_error_improvement_full.npz"
OUT_FIG = FIGURE_DIR / "predrnnv2_ls_lat_error_improvement_heatmap.png"

ACTIVE_UVST = ("U", "V", "S", "T")
WINDOW = 3
HORIZON = 3
BATCH_SIZE = 16
LS_BIN_WIDTH = 5.0


def load_compare_module():
    sys.path.insert(0, str(MODEL_DIR))
    module_path = MODEL_DIR / "predrnnv2_phasewarp_compare.py"
    spec = importlib.util.spec_from_file_location("predrnnv2_phasewarp_compare_for_heatmap", module_path)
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


class FullTestSequenceDataset(Dataset):
    def __init__(self, feature_cubes: dict[str, np.ndarray], y_raw: np.ndarray, ls_raw: np.ndarray):
        self.input_keys = ("O3",) + ACTIVE_UVST
        self.x_raw = np.stack([feature_cubes[key] for key in self.input_keys], axis=-1).astype(np.float32)
        self.y_raw = np.asarray(y_raw, dtype=np.float32)
        self.ls_raw = np.asarray(ls_raw, dtype=np.float32)

        self.time_steps, self.lat_size, self.lon_size, self.channels = self.x_raw.shape
        self.split_time_idx = int(0.8 * self.time_steps)
        self.split_sample_idx = max(
            0,
            min(self.split_time_idx - WINDOW - HORIZON + 1, self.time_steps - WINDOW - HORIZON + 1),
        )
        self.start_indices = np.arange(self.split_sample_idx, self.time_steps - WINDOW - HORIZON + 1)

        train_x = self.x_raw[: self.split_time_idx]
        self.x_mean = np.zeros((self.channels, self.lat_size, self.lon_size), dtype=np.float32)
        self.x_scale = np.ones_like(self.x_mean)
        for channel_idx in range(self.channels):
            scaler = StandardScaler()
            scaler.fit(train_x[..., channel_idx].reshape(self.split_time_idx, -1))
            self.x_mean[channel_idx] = scaler.mean_.reshape(self.lat_size, self.lon_size).astype(np.float32)
            self.x_scale[channel_idx] = scaler.scale_.reshape(self.lat_size, self.lon_size).astype(np.float32)

        train_y = self.y_raw[: self.split_time_idx]
        self.y_mean = np.float32(train_y.mean())
        self.y_std = np.float32(train_y.std())

    def __len__(self) -> int:
        return len(self.start_indices)

    def __getitem__(self, idx: int):
        start = int(self.start_indices[idx])
        x = self.x_raw[start : start + WINDOW]
        x_scaled = np.empty((WINDOW, self.channels, self.lat_size, self.lon_size), dtype=np.float32)
        for channel_idx in range(self.channels):
            x_scaled[:, channel_idx] = (x[..., channel_idx] - self.x_mean[channel_idx]) / self.x_scale[channel_idx]

        target = self.y_raw[start + WINDOW : start + WINDOW + HORIZON]
        target_scaled = (target - self.y_mean) / (self.y_std + 1e-6)
        input_ls = self.ls_raw[start : start + WINDOW].astype(np.float32)
        target_ls = self.ls_raw[start + WINDOW : start + WINDOW + HORIZON].astype(np.float32)
        return (
            torch.from_numpy(x_scaled),
            torch.from_numpy(input_ls),
            torch.from_numpy(target_scaled),
            torch.from_numpy(target_ls),
        )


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


def collect_or_load_reduction() -> dict[str, np.ndarray]:
    if OUT_NPZ.exists():
        data = np.load(OUT_NPZ)
        return {key: data[key] for key in data.files}

    module = load_compare_module()
    feature_cubes, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    dataset = FullTestSequenceDataset(feature_cubes, y_raw, ls_raw)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_model = build_model(module, use_phase_warp=False, lat_size=dataset.lat_size, lon_size=dataset.lon_size).to(device)
    phase_model = build_model(module, use_phase_warp=True, lat_size=dataset.lat_size, lon_size=dataset.lon_size).to(device)

    if not RAW_WEIGHT.exists() or not PHASE_WEIGHT.exists():
        raise FileNotFoundError(f"Missing weights: {RAW_WEIGHT} or {PHASE_WEIGHT}")
    raw_model.load_state_dict(torch.load(RAW_WEIGHT, map_location=device))
    phase_model.load_state_dict(torch.load(PHASE_WEIGHT, map_location=device))
    raw_model.eval()
    phase_model.eval()

    reductions = []
    target_lss = []
    scale = dataset.y_std + 1e-6

    with torch.no_grad():
        for batch_idx, (xb, lsb, yb, target_lsb) in enumerate(loader, start=1):
            xb = xb.to(device)
            lsb = lsb.to(device)
            raw_pred = raw_model(xb, lsb).cpu().numpy() * scale + dataset.y_mean
            phase_pred = phase_model(xb, lsb).cpu().numpy() * scale + dataset.y_mean
            truth = yb.numpy() * scale + dataset.y_mean
            reductions.append(np.abs(raw_pred - truth) - np.abs(phase_pred - truth))
            target_lss.append(target_lsb.numpy())
            if batch_idx % 20 == 0:
                print(f"Processed {batch_idx * BATCH_SIZE} / {len(dataset)} samples")

    reduction = np.concatenate(reductions, axis=0).astype(np.float32)
    target_ls = np.concatenate(target_lss, axis=0).astype(np.float32)
    lat = read_latitudes()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        reduction=reduction,
        target_ls=target_ls,
        lat=lat,
        y_mean=np.asarray(dataset.y_mean),
        y_std=np.asarray(dataset.y_std),
        split_time_idx=np.asarray(dataset.split_time_idx),
        start_indices=dataset.start_indices,
    )
    return {"reduction": reduction, "target_ls": target_ls, "lat": lat}


def bin_ls_lat(reduction: np.ndarray, target_ls: np.ndarray, lat: np.ndarray):
    # reduction: [samples, horizon, lat, lon]. Average longitude first, then bin by target Ls.
    reduction_lat = reduction.mean(axis=-1)  # [samples, horizon, lat]
    lat_order = np.argsort(lat)
    lat_sorted = lat[lat_order]
    reduction_lat = reduction_lat[:, :, lat_order]

    ls_mod = np.mod(target_ls, 360.0)
    ls_edges = np.arange(0.0, 360.0 + LS_BIN_WIDTH, LS_BIN_WIDTH, dtype=np.float32)
    ls_centers = 0.5 * (ls_edges[:-1] + ls_edges[1:])

    heatmap = np.full((len(lat_sorted), len(ls_centers)), np.nan, dtype=np.float32)
    counts = np.zeros(len(ls_centers), dtype=np.int32)

    flat_ls = ls_mod.reshape(-1)
    flat_reduction = reduction_lat.reshape(-1, len(lat_sorted))
    bin_indices = np.digitize(flat_ls, ls_edges, right=False) - 1
    bin_indices = np.clip(bin_indices, 0, len(ls_centers) - 1)

    for bin_idx in range(len(ls_centers)):
        mask = bin_indices == bin_idx
        counts[bin_idx] = int(mask.sum())
        if np.any(mask):
            heatmap[:, bin_idx] = np.nanmean(flat_reduction[mask], axis=0)

    return heatmap, ls_edges, ls_centers, lat_sorted, counts


def style_axes(ax):
    ax.tick_params(axis="both", labelsize=8.5, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(len(centers) + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


def plot_heatmap() -> None:
    data = collect_or_load_reduction()
    heatmap, ls_edges, ls_centers, lat_sorted, counts = bin_ls_lat(data["reduction"], data["target_ls"], data["lat"])
    lat_edges = centers_to_edges(lat_sorted)

    limit = float(np.nanpercentile(np.abs(heatmap), 98))
    limit = max(limit, 0.15)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
        }
    )

    fig = plt.figure(figsize=(8.9, 4.7))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 0.035],
        height_ratios=[0.18, 1.0],
        left=0.08,
        right=0.92,
        top=0.90,
        bottom=0.14,
        hspace=0.08,
        wspace=0.04,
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
        ax.axvline(x, color="black", linewidth=0.55, alpha=0.25)
    ax.set_xlim(0, 360)
    ax.set_ylim(float(lat_sorted.min()), float(lat_sorted.max()))
    ax.set_xlabel("Solar longitude Ls (deg)", fontsize=9.5)
    ax.set_ylabel("Latitude (deg)", fontsize=9.5)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.set_yticks(np.arange(-90, 91, 30))
    style_axes(ax)

    ax_count.bar(ls_centers, counts, width=LS_BIN_WIDTH * 0.9, color="#4b6f9f", alpha=0.75, linewidth=0)
    ax_count.set_xlim(0, 360)
    ax_count.set_ylabel("N", fontsize=8.5)
    ax_count.set_xticks([])
    ax_count.tick_params(axis="y", labelsize=7.5, length=2.5)
    for spine in ax_count.spines.values():
        spine.set_linewidth(0.7)
    ax_count.spines["top"].set_visible(False)
    ax_count.spines["right"].set_visible(False)

    fig.suptitle("Ls-latitude structure of PhaseWarp error reduction", fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(
        0.08,
        0.045,
        "Positive values indicate lower absolute ozone prediction error after PhaseWarp; values are averaged over longitude and prediction horizon.",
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
