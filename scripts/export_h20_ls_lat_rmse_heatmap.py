"""Export Ls-latitude RMSE improvement heatmaps for the main horizon-20 experiment.

This script aligns with the held-out PredRNNv2 horizon-20 comparison used by the
stepwise error curves. For each Ls-latitude bin, it computes

    RMSE(raw) - RMSE(SPHERE)

and the corresponding relative improvement rate

    (RMSE(raw) - RMSE(SPHERE)) / RMSE(raw) * 100%.

Both metrics aggregate over all held-out samples, all lead steps, and all
longitudes that fall into the same target-Ls bin.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = ROOT / "models"
FIGURE_DIR = ROOT / "figures"
DEFENSE_IMG_DIR = ROOT / "defense_ppt_sphere" / "images"

WINDOW = 3
HORIZON = 20
BATCH_SIZE = 4
DEFAULT_LS_BIN_WIDTH = 2.5
ACTIVE_UVST = ("U", "V", "S", "T")
HIDDEN_DIMS = [32, 32]
FILTER_SIZE = 3

RAW_WEIGHT_NAME = "import_20260515_h20_stepwise__predrnnv2_raw_o3_uvst_h20.pth"
SPHERE_WEIGHT_NAME = "import_20260515_h20_stepwise__predrnnv2_phasewarp_o3_uvst_h20.pth"
OUT_ABS_FIG = FIGURE_DIR / "predrnnv2_h20_ls_lat_rmse_improvement_heatmap.png"
OUT_REL_FIG = FIGURE_DIR / "predrnnv2_h20_ls_lat_relative_improvement_heatmap.png"


def find_unique_file(name: str) -> Path:
    matches = sorted(MODELS_ROOT.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find required file: {name}")
    if len(matches) > 1:
        raise RuntimeError(f"Found multiple matches for {name}: {matches}")
    return matches[0]


def load_compare_module():
    module_path = find_unique_file("predrnnv2_phasewarp_compare.py")
    module_dir = module_path.parent
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location("predrnnv2_phasewarp_compare_h20_heatmap", module_path)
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


class HeldoutSequenceDataset(Dataset):
    def __init__(
        self,
        feature_cubes: dict[str, np.ndarray],
        y_raw: np.ndarray,
        ls_raw: np.ndarray,
        window: int,
        horizon: int,
        active_uvst: tuple[str, ...],
    ):
        self.window = window
        self.horizon = horizon
        self.input_keys = ("O3",) + active_uvst

        self.x_raw = np.stack([feature_cubes[key] for key in self.input_keys], axis=-1).astype(np.float32)
        self.y_raw = np.asarray(y_raw, dtype=np.float32)
        self.ls_raw = np.asarray(ls_raw, dtype=np.float32)

        self.time_steps, self.lat_size, self.lon_size, self.channels = self.x_raw.shape
        self.split_time_idx = int(0.8 * self.time_steps)
        self.split_sample_idx = max(
            0,
            min(self.split_time_idx - self.window - self.horizon + 1, self.time_steps - self.window - self.horizon + 1),
        )
        self.start_indices = np.arange(self.split_sample_idx, self.time_steps - self.window - self.horizon + 1)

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
        x = self.x_raw[start : start + self.window]
        x_scaled = np.empty((self.window, self.channels, self.lat_size, self.lon_size), dtype=np.float32)
        for channel_idx in range(self.channels):
            scale = self.x_scale[channel_idx]
            x_scaled[:, channel_idx] = (x[..., channel_idx] - self.x_mean[channel_idx]) / scale

        target = self.y_raw[start + self.window : start + self.window + self.horizon]
        target_scaled = (target - self.y_mean) / (self.y_std + 1e-6)
        input_ls = self.ls_raw[start : start + self.window].astype(np.float32)
        target_ls = self.ls_raw[start + self.window : start + self.window + self.horizon].astype(np.float32)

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
        hidden_dims=HIDDEN_DIMS,
        filter_size=FILTER_SIZE,
    )


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(len(centers) + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


def cache_name_for_bin_width(ls_bin_width: float) -> str:
    width_tag = str(ls_bin_width).replace(".", "p")
    return f"predrnnv2_h20_ls_lat_rmse_heatmap_lsbin_{width_tag}.npz"


def select_test_coverage_window(
    values: np.ndarray,
    ls_centers: np.ndarray,
    pair_count: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid_idx = np.flatnonzero(pair_count > 0)
    if len(valid_idx) == 0:
        raise RuntimeError("No non-empty Ls bins found in the held-out test set.")

    ordered_idx = valid_idx
    ordered_centers = ls_centers[ordered_idx]
    ordered_values = values[:, ordered_idx]
    ordered_counts = pair_count[ordered_idx]

    wrap_mask = ordered_centers >= 180.0
    display_centers = ordered_centers.copy()
    display_centers[wrap_mask] -= 360.0
    sort_idx = np.argsort(display_centers)

    display_centers = display_centers[sort_idx]
    ordered_centers = ordered_centers[sort_idx]
    ordered_values = ordered_values[:, sort_idx]
    ordered_counts = ordered_counts[sort_idx]
    display_edges = centers_to_edges(display_centers)
    return ordered_values, ordered_centers, display_centers, display_edges, ordered_counts


def compute_or_load_heatmaps(force: bool = False, ls_bin_width: float = DEFAULT_LS_BIN_WIDTH) -> dict[str, np.ndarray]:
    raw_weight = find_unique_file(RAW_WEIGHT_NAME)
    sphere_weight = find_unique_file(SPHERE_WEIGHT_NAME)
    result_dir = raw_weight.parent
    cache_path = result_dir / cache_name_for_bin_width(ls_bin_width)

    if cache_path.exists() and not force:
        data = np.load(cache_path)
        return {key: data[key] for key in data.files}

    module = load_compare_module()
    feature_cubes, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    dataset = HeldoutSequenceDataset(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        window=WINDOW,
        horizon=HORIZON,
        active_uvst=ACTIVE_UVST,
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    lat = read_latitudes()
    lat_order = np.argsort(lat)
    lat_sorted = lat[lat_order]

    ls_edges = np.arange(0.0, 360.0 + ls_bin_width, ls_bin_width, dtype=np.float32)
    ls_centers = 0.5 * (ls_edges[:-1] + ls_edges[1:])

    raw_sq_sum = np.zeros((len(lat_sorted), len(ls_centers)), dtype=np.float64)
    sphere_sq_sum = np.zeros_like(raw_sq_sum)
    elem_count = np.zeros_like(raw_sq_sum, dtype=np.int64)
    pair_count = np.zeros(len(ls_centers), dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_model = build_model(module, use_phase_warp=False, lat_size=dataset.lat_size, lon_size=dataset.lon_size).to(device)
    sphere_model = build_model(module, use_phase_warp=True, lat_size=dataset.lat_size, lon_size=dataset.lon_size).to(device)
    raw_model.load_state_dict(torch.load(raw_weight, map_location=device))
    sphere_model.load_state_dict(torch.load(sphere_weight, map_location=device))
    raw_model.eval()
    sphere_model.eval()

    scale = float(dataset.y_std + 1e-6)
    with torch.no_grad():
        for batch_idx, (xb, lsb, yb, target_lsb) in enumerate(loader, start=1):
            xb = xb.to(device)
            lsb = lsb.to(device)

            truth = yb.numpy() * scale + dataset.y_mean
            raw_pred = raw_model(xb, lsb).cpu().numpy() * scale + dataset.y_mean
            sphere_pred = sphere_model(xb, lsb).cpu().numpy() * scale + dataset.y_mean

            raw_sq = np.square(raw_pred - truth)[:, :, lat_order, :]
            sphere_sq = np.square(sphere_pred - truth)[:, :, lat_order, :]
            target_ls = np.mod(target_lsb.numpy(), 360.0)

            flat_ls = target_ls.reshape(-1)
            flat_raw_sq = raw_sq.reshape(-1, len(lat_sorted), raw_sq.shape[-1])
            flat_sphere_sq = sphere_sq.reshape(-1, len(lat_sorted), sphere_sq.shape[-1])

            bin_indices = np.digitize(flat_ls, ls_edges, right=False) - 1
            bin_indices = np.clip(bin_indices, 0, len(ls_centers) - 1)

            for bin_idx in np.unique(bin_indices):
                mask = bin_indices == bin_idx
                selected_raw_sq = flat_raw_sq[mask]
                selected_sphere_sq = flat_sphere_sq[mask]

                raw_sq_sum[:, bin_idx] += selected_raw_sq.sum(axis=(0, 2))
                sphere_sq_sum[:, bin_idx] += selected_sphere_sq.sum(axis=(0, 2))

                added_pairs = int(mask.sum())
                added_elements_per_lat = added_pairs * selected_raw_sq.shape[-1]
                elem_count[:, bin_idx] += added_elements_per_lat
                pair_count[bin_idx] += added_pairs

            if batch_idx % 25 == 0:
                print(f"Processed {min(batch_idx * BATCH_SIZE, len(dataset))} / {len(dataset)} held-out sequences")

    valid = elem_count > 0
    raw_rmse = np.full_like(raw_sq_sum, np.nan, dtype=np.float32)
    sphere_rmse = np.full_like(sphere_sq_sum, np.nan, dtype=np.float32)
    raw_rmse[valid] = np.sqrt(raw_sq_sum[valid] / elem_count[valid]).astype(np.float32)
    sphere_rmse[valid] = np.sqrt(sphere_sq_sum[valid] / elem_count[valid]).astype(np.float32)

    abs_improve = raw_rmse - sphere_rmse
    rel_improve = np.full_like(abs_improve, np.nan, dtype=np.float32)
    rel_improve[valid] = (abs_improve[valid] / np.maximum(raw_rmse[valid], 1e-6) * 100.0).astype(np.float32)

    result_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        raw_rmse=raw_rmse,
        sphere_rmse=sphere_rmse,
        abs_improve=abs_improve,
        rel_improve=rel_improve,
        lat=lat_sorted,
        ls_edges=ls_edges,
        ls_centers=ls_centers,
        elem_count=elem_count,
        pair_count=pair_count,
        window=np.asarray(WINDOW, dtype=np.int32),
        horizon=np.asarray(HORIZON, dtype=np.int32),
        ls_bin_width=np.asarray(ls_bin_width, dtype=np.float32),
    )

    return {
        "raw_rmse": raw_rmse,
        "sphere_rmse": sphere_rmse,
        "abs_improve": abs_improve,
        "rel_improve": rel_improve,
        "lat": lat_sorted,
        "ls_edges": ls_edges,
        "ls_centers": ls_centers,
        "pair_count": pair_count,
        "ls_bin_width": np.asarray(ls_bin_width, dtype=np.float32),
    }


def build_sparse_ticks(display_centers: np.ndarray, original_centers: np.ndarray, max_ticks: int = 12) -> tuple[np.ndarray, list[str]]:
    stride = max(1, int(np.ceil(len(display_centers) / max_ticks)))
    tick_idx = np.arange(0, len(display_centers), stride, dtype=int)
    if tick_idx[-1] != len(display_centers) - 1:
        tick_idx = np.append(tick_idx, len(display_centers) - 1)
    tick_positions = display_centers[tick_idx]
    tick_labels = [f"{value:.1f}".rstrip("0").rstrip(".") for value in original_centers[tick_idx]]
    return tick_positions, tick_labels


def plot_heatmap(
    values: np.ndarray,
    lat: np.ndarray,
    ls_centers: np.ndarray,
    pair_count: np.ndarray,
    out_path: Path,
    *,
    title: str,
    cbar_label: str,
    footer: str,
    min_limit: float,
    ls_bin_width: float,
) -> None:
    lat_edges = centers_to_edges(lat)
    values_window, ls_centers_window, display_centers, display_edges, pair_count_window = select_test_coverage_window(
        values,
        ls_centers,
        pair_count,
    )
    tick_positions, tick_labels = build_sparse_ticks(display_centers, ls_centers_window)
    limit = float(np.nanpercentile(np.abs(values), 98))
    limit = max(limit, min_limit)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
        }
    )

    fig = plt.figure(figsize=(9.2, 4.95))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 0.035],
        height_ratios=[0.18, 1.0],
        left=0.08,
        right=0.92,
        top=0.89,
        bottom=0.15,
        hspace=0.08,
        wspace=0.04,
    )

    ax_count = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])
    cax = fig.add_subplot(grid[1, 1])

    mesh = ax.pcolormesh(display_edges, lat_edges, values_window, cmap="RdBu", norm=norm, shading="auto")
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(cbar_label, fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8, length=2.5)
    cbar.ax.text(1.65, 1.01, "SPHERE better", transform=cbar.ax.transAxes, fontsize=7, ha="left", va="bottom")
    cbar.ax.text(1.65, -0.01, "Raw better", transform=cbar.ax.transAxes, fontsize=7, ha="left", va="top")

    ax.axhline(0, color="black", linewidth=0.7, alpha=0.55)
    ax.axvline(0, color="black", linewidth=0.65, alpha=0.3)
    ax.set_xlim(float(display_edges[0]), float(display_edges[-1]))
    ax.set_ylim(float(lat_edges.min()), float(lat_edges.max()))
    ax.set_xlabel("Solar longitude Ls (deg)", fontsize=9.5)
    ax.set_ylabel("Latitude (deg)", fontsize=9.5)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=0)
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.tick_params(axis="both", labelsize=8.5, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax_count.bar(display_centers, pair_count_window, width=ls_bin_width * 0.88, color="#516f9b", alpha=0.8, linewidth=0)
    ax_count.set_xlim(float(display_edges[0]), float(display_edges[-1]))
    ax_count.set_ylabel("N", fontsize=8.5)
    ax_count.set_xticks([])
    ax_count.tick_params(axis="y", labelsize=7.5, length=2.5)
    for spine in ax_count.spines.values():
        spine.set_linewidth(0.7)
    ax_count.spines["top"].set_visible(False)
    ax_count.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.975)
    fig.text(0.08, 0.055, footer, fontsize=8.2, color="#333333")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def copy_primary_outputs(primary: str) -> None:
    DEFENSE_IMG_DIR.mkdir(parents=True, exist_ok=True)
    primary_source = OUT_ABS_FIG if primary == "absolute" else OUT_REL_FIG
    shutil.copy2(primary_source, DEFENSE_IMG_DIR / "error_heatmap.png")
    shutil.copy2(OUT_REL_FIG, DEFENSE_IMG_DIR / "error_heatmap_relative.png")
    shutil.copy2(OUT_ABS_FIG, DEFENSE_IMG_DIR / "error_heatmap_absolute.png")
    print(f"Updated defense image: {DEFENSE_IMG_DIR / 'error_heatmap.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Ls-latitude RMSE improvement heatmaps for the horizon-20 main experiment.")
    parser.add_argument("--force", action="store_true", help="Recompute the cache even if it already exists.")
    parser.add_argument(
        "--primary",
        choices=("absolute", "relative"),
        default="absolute",
        help="Which figure should be copied to defense_ppt_sphere/images/error_heatmap.png.",
    )
    parser.add_argument(
        "--ls-bin-width",
        type=float,
        default=DEFAULT_LS_BIN_WIDTH,
        help="Ls bin width in degrees. Default is 2.5 for a finer test-season heatmap.",
    )
    args = parser.parse_args()

    data = compute_or_load_heatmaps(force=args.force, ls_bin_width=args.ls_bin_width)

    plot_heatmap(
        data["abs_improve"],
        data["lat"],
        data["ls_centers"],
        data["pair_count"],
        OUT_ABS_FIG,
        title="Season-latitude structure of SPHERE RMSE improvement",
        cbar_label="RMSE improvement\nRMSE(raw) - RMSE(SPHERE)",
        footer=f"Held-out horizon-20 PredRNNv2 experiment; horizontal axis is restricted to the actual test-season coverage with Ls bins of {args.ls_bin_width:g} deg.",
        min_limit=0.05,
        ls_bin_width=args.ls_bin_width,
    )

    plot_heatmap(
        data["rel_improve"],
        data["lat"],
        data["ls_centers"],
        data["pair_count"],
        OUT_REL_FIG,
        title="Season-latitude structure of relative RMSE improvement",
        cbar_label="Relative RMSE improvement (%)",
        footer=f"Relative improvement is computed on the same held-out horizon-20 protocol using {args.ls_bin_width:g} deg Ls bins over the test-season coverage only.",
        min_limit=2.0,
        ls_bin_width=args.ls_bin_width,
    )

    copy_primary_outputs(primary=args.primary)
    print(
        "Absolute heatmap range: "
        f"[{np.nanmin(data['abs_improve']):.4f}, {np.nanmax(data['abs_improve']):.4f}]"
    )
    print(
        "Relative heatmap range: "
        f"[{np.nanmin(data['rel_improve']):.2f}%, {np.nanmax(data['rel_improve']):.2f}%]"
    )


if __name__ == "__main__":
    main()
