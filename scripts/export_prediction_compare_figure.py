from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "模型消融实验" / "训练模型"
RESULT_DIR = ROOT / "模型消融实验" / "训练结果"
OUT_DIR = ROOT / "figures"
OUT_NPZ = RESULT_DIR / "predrnnv2_prediction_compare_selected.npz"
OUT_FIG = OUT_DIR / "predrnnv2_raw_phasewarp_prediction_compare.png"
OVERLEAF_OUT = ROOT / "overleaf_一稿V3" / "figures" / "figure_10.png"


def build_ozone_cmap() -> LinearSegmentedColormap:
    colors = [
        "#13041F",
        "#311262",
        "#2343B5",
        "#0C86F6",
        "#17C5D6",
        "#25C26F",
        "#B5DE2B",
        "#FDE725",
        "#FFB000",
        "#FF5A36",
        "#B90F23",
    ]
    cmap = LinearSegmentedColormap.from_list("ozone_satellite", colors, N=256)
    cmap.set_bad("#0C111B")
    return cmap


def format_degree_ticks(values: list[float], axis: str) -> list[str]:
    labels: list[str] = []
    for value in values:
        abs_value = int(abs(value))
        if axis == "lon":
            if value < 0:
                labels.append(f"{abs_value}W")
            elif value > 0:
                labels.append(f"{abs_value}E")
            else:
                labels.append("0")
        else:
            if value < 0:
                labels.append(f"{abs_value}S")
            elif value > 0:
                labels.append(f"{abs_value}N")
            else:
                labels.append("0")
    return labels


def style_map_axis(ax, show_x: bool, show_y: bool) -> None:
    x_ticks = [-180, -90, 0, 90, 180]
    y_ticks = [-60, 0, 60]
    ax.set_facecolor("#0B1320")
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels(format_degree_ticks(x_ticks, "lon") if show_x else [])
    ax.set_yticklabels(format_degree_ticks(y_ticks, "lat") if show_y else [])
    ax.grid(color="white", linestyle="--", linewidth=0.52, alpha=0.18)
    ax.tick_params(labelsize=7.8, length=2.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.80)
        spine.set_edgecolor("#243447")


def sync_to_overleaf(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def load_compare_module():
    sys.path.insert(0, str(MODEL_DIR))
    spec = importlib.util.spec_from_file_location(
        "predrnnv2_phasewarp_compare_for_plot",
        MODEL_DIR / "predrnnv2_phasewarp_compare.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load PredRNNv2 compare module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_lat_lon() -> tuple[np.ndarray, np.ndarray]:
    import netCDF4 as nc

    files = sorted((ROOT / "Dataset" / "OpenMars").glob("*.nc"))
    if not files:
        raise FileNotFoundError("No OpenMars files found.")
    with nc.Dataset(files[0]) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
    return lat, lon


class TestSequenceDataset(Dataset):
    def __init__(self, x_raw, y_raw, ls_raw, window: int, horizon: int):
        self.x_raw = np.asarray(x_raw, dtype=np.float32)
        self.y_raw = np.asarray(y_raw, dtype=np.float32)
        self.ls_raw = np.asarray(ls_raw, dtype=np.float32)
        self.window = window
        self.horizon = horizon

        self.time_steps, self.lat_size, self.lon_size, self.channels = self.x_raw.shape
        self.split_time_idx = int(0.8 * self.time_steps)
        self.split_sample_idx = max(
            0,
            min(self.split_time_idx - window - horizon + 1, self.time_steps - window - horizon + 1),
        )
        self.start_indices = np.arange(self.split_sample_idx, self.time_steps - window - horizon + 1)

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
            x_scaled[:, channel_idx] = (x[..., channel_idx] - self.x_mean[channel_idx]) / self.x_scale[channel_idx]

        y = self.y_raw[start + self.window : start + self.window + self.horizon]
        y_scaled = (y - self.y_mean) / (self.y_std + 1e-6)
        ls = self.ls_raw[start : start + self.window].astype(np.float32)
        return torch.from_numpy(x_scaled), torch.from_numpy(ls), torch.from_numpy(y_scaled), idx


def build_model(module, use_phase_warp: bool, horizon: int, lat_size: int, lon_size: int):
    return module.PredRNNv2Forecaster(
        pred_len=horizon,
        lat_size=lat_size,
        lon_size=lon_size,
        use_phase_warp=use_phase_warp,
        hidden_dims=[32, 32],
        filter_size=3,
    )


def metric_summary(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    pred_flat = pred.reshape(-1)
    true_flat = true.reshape(-1)
    rmse = float(np.sqrt(np.mean((pred_flat - true_flat) ** 2)))
    mae = float(np.mean(np.abs(pred_flat - true_flat)))
    ss_res = float(np.sum((true_flat - pred_flat) ** 2))
    ss_tot = float(np.sum((true_flat - np.mean(true_flat)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))
    smape = float(np.mean(2.0 * np.abs(pred_flat - true_flat) / (np.abs(true_flat) + np.abs(pred_flat) + 1e-6)))
    return {"rmse": rmse, "mae": mae, "r2": r2, "smape": smape}


def collect_predictions():
    module = load_compare_module()
    x_raw, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    dataset = TestSequenceDataset(x_raw, y_raw, ls_raw, window=3, horizon=3)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    raw_model = build_model(module, False, 3, dataset.lat_size, dataset.lon_size).to(device)
    phase_model = build_model(module, True, 3, dataset.lat_size, dataset.lon_size).to(device)

    raw_path = RESULT_DIR / "predrnnv2_raw.pth"
    phase_path = RESULT_DIR / "predrnnv2_phasewarp.pth"
    if not raw_path.exists() or not phase_path.exists():
        raise FileNotFoundError(f"Missing weights: {raw_path} or {phase_path}")

    raw_model.load_state_dict(torch.load(raw_path, map_location=device))
    phase_model.load_state_dict(torch.load(phase_path, map_location=device))
    raw_model.eval()
    phase_model.eval()

    trues = []
    raw_preds = []
    phase_preds = []
    test_indices = []

    with torch.no_grad():
        for xb, lsb, yb, idxb in loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            pred_raw = raw_model(xb, lsb).cpu().numpy()
            pred_phase = phase_model(xb, lsb).cpu().numpy()
            true = yb.numpy()

            scale = dataset.y_std + 1e-6
            raw_preds.append(pred_raw * scale + dataset.y_mean)
            phase_preds.append(pred_phase * scale + dataset.y_mean)
            trues.append(true * scale + dataset.y_mean)
            test_indices.append(idxb.numpy())

    true_all = np.concatenate(trues, axis=0)
    raw_all = np.concatenate(raw_preds, axis=0)
    phase_all = np.concatenate(phase_preds, axis=0)
    test_indices = np.concatenate(test_indices, axis=0)

    raw_rmse = np.sqrt(np.mean((raw_all - true_all) ** 2, axis=(1, 2, 3)))
    phase_rmse = np.sqrt(np.mean((phase_all - true_all) ** 2, axis=(1, 2, 3)))
    improvement = raw_rmse - phase_rmse
    true_std = np.std(true_all, axis=(1, 2, 3))
    true_p98 = np.percentile(true_all, 98, axis=(1, 2, 3))

    mask = (
        (improvement > np.percentile(improvement, 70))
        & (true_std > np.percentile(true_std, 40))
        & (true_p98 < np.percentile(true_p98, 75))
    )
    if np.any(mask):
        candidate_indices = np.where(mask)[0]
        target_improvement = np.percentile(improvement[mask], 78)
        selected_pos = candidate_indices[np.argmin(np.abs(improvement[candidate_indices] - target_improvement))]
    else:
        selected_pos = int(np.argmax(improvement))

    test_idx = int(test_indices[selected_pos])
    start_idx = int(dataset.start_indices[test_idx])
    target_slice = slice(start_idx + dataset.window, start_idx + dataset.window + dataset.horizon)
    target_ls = dataset.ls_raw[target_slice]

    overall_raw = metric_summary(raw_all, true_all)
    overall_phase = metric_summary(phase_all, true_all)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        y_true=true_all[selected_pos],
        y_pred_raw=raw_all[selected_pos],
        y_pred_phasewarp=phase_all[selected_pos],
        target_ls=target_ls,
        selected_test_index=test_idx,
        selected_start_index=start_idx,
        raw_rmse_per_sample=raw_rmse,
        phase_rmse_per_sample=phase_rmse,
        improvement_per_sample=improvement,
        overall_raw=np.array([overall_raw["rmse"], overall_raw["mae"], overall_raw["r2"], overall_raw["smape"]]),
        overall_phase=np.array([overall_phase["rmse"], overall_phase["mae"], overall_phase["r2"], overall_phase["smape"]]),
    )

    print(f"Saved selected predictions to {OUT_NPZ}")
    print(
        "Overall Raw      | "
        f"RMSE={overall_raw['rmse']:.4f}, MAE={overall_raw['mae']:.4f}, "
        f"R2={overall_raw['r2']:.4f}, SMAPE={overall_raw['smape']:.2%}"
    )
    print(
        "Overall PhaseWarp| "
        f"RMSE={overall_phase['rmse']:.4f}, MAE={overall_phase['mae']:.4f}, "
        f"R2={overall_phase['r2']:.4f}, SMAPE={overall_phase['smape']:.2%}"
    )
    print(
        f"Selected sample test_index={test_idx}, start_index={start_idx}, "
        f"Raw RMSE={raw_rmse[selected_pos]:.4f}, PhaseWarp RMSE={phase_rmse[selected_pos]:.4f}"
    )


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(len(centers) + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


def orient_for_plot(field: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return np.flip(field, axis=-2) if lat[0] > lat[-1] else field


def draw_smoothed_panel(
    ax,
    field: np.ndarray,
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    *,
    cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    norm=None,
    contour_levels: np.ndarray | None = None,
):
    masked = np.ma.masked_invalid(field)
    extent = [float(lon_edges[0]), float(lon_edges[-1]), float(lat_edges[0]), float(lat_edges[-1])]
    image = ax.imshow(
        masked,
        extent=extent,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
    )
    if contour_levels is not None and np.isfinite(masked).any():
        lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
        lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
        ax.contour(
            lon_centers,
            lat_centers,
            masked,
            levels=contour_levels,
            colors="black",
            linewidths=0.30,
            alpha=0.28,
        )
    return image


def plot_figure():
    if not OUT_NPZ.exists():
        collect_predictions()

    data = np.load(OUT_NPZ)
    true = data["y_true"]
    raw = data["y_pred_raw"]
    phase = data["y_pred_phasewarp"]
    target_ls = data["target_ls"]

    lat, lon = read_lat_lon()
    lat_plot = np.sort(lat)
    lon_edges = centers_to_edges(lon)
    lat_edges = centers_to_edges(lat_plot)

    reduction = np.abs(raw - true) - np.abs(phase - true)
    rows = [
        ("Observed", true, "field"),
        ("Raw", raw, "field"),
        ("SPHERE", phase, "field"),
        ("Improvement", reduction, "reduction"),
    ]

    field_stack = np.concatenate([true, raw, phase], axis=0)
    field_vmin, field_vmax = np.nanpercentile(field_stack, [1.5, 98.5])
    reduction_limit = float(np.nanpercentile(np.abs(reduction), 98))
    reduction_limit = max(reduction_limit, 0.5)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 320,
        }
    )

    ozone_cmap = build_ozone_cmap()
    fig = plt.figure(figsize=(11.0, 9.6), constrained_layout=False)
    grid = fig.add_gridspec(
        4,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.042],
        height_ratios=[1.0, 1.0, 1.0, 1.0],
        left=0.082,
        right=0.945,
        top=0.935,
        bottom=0.078,
        wspace=0.08,
        hspace=0.13,
    )
    axes = np.array([[fig.add_subplot(grid[row_idx, col_idx]) for col_idx in range(3)] for row_idx in range(4)])
    field_mappable = None
    reduction_mappable = None

    for row_idx, (row_label, array, kind) in enumerate(rows):
        for step_idx in range(3):
            ax = axes[row_idx, step_idx]
            field = orient_for_plot(array[step_idx], lat)
            if kind == "field":
                mesh = draw_smoothed_panel(
                    ax,
                    field,
                    lon_edges,
                    lat_edges,
                    cmap=ozone_cmap,
                    vmin=float(field_vmin),
                    vmax=float(field_vmax),
                    contour_levels=None,
                )
                field_mappable = mesh
            else:
                norm = TwoSlopeNorm(vmin=-reduction_limit, vcenter=0.0, vmax=reduction_limit)
                mesh = draw_smoothed_panel(
                    ax,
                    field,
                    lon_edges,
                    lat_edges,
                    cmap="RdBu",
                    norm=norm,
                    contour_levels=None,
                )
                reduction_mappable = mesh

            if row_idx == 0:
                ax.set_title(f"t+{step_idx + 1}\nLs={target_ls[step_idx] % 360:.1f} deg", fontsize=10.0, fontweight="bold")
            if step_idx == 0:
                ax.set_ylabel(f"{row_label}\nLatitude", fontsize=9.0)
            else:
                ax.set_ylabel("")
            if row_idx == len(rows) - 1:
                ax.set_xlabel("Longitude", fontsize=8.8)
            else:
                ax.set_xlabel("")
            ax.set_xlim(float(lon_edges.min()), float(lon_edges.max()))
            ax.set_ylim(float(lat_edges.min()), float(lat_edges.max()))
            style_map_axis(ax, show_x=(row_idx == len(rows) - 1), show_y=(step_idx == 0))

    assert field_mappable is not None and reduction_mappable is not None
    cax1 = fig.add_subplot(grid[:3, 3])
    cbar1 = fig.colorbar(field_mappable, cax=cax1)
    cbar1.set_label("O3 column", fontsize=8.6)
    cbar1.ax.tick_params(labelsize=7.6, length=2.4)

    cax2 = fig.add_subplot(grid[3, 3])
    cbar2 = fig.colorbar(reduction_mappable, cax=cax2)
    cbar2.set_label("SPHERE gain", fontsize=8.6)
    cbar2.ax.tick_params(labelsize=7.6, length=2.4)
    cbar2.ax.text(1.55, 1.02, "better", transform=cbar2.ax.transAxes, fontsize=6.8, ha="left", va="bottom")
    cbar2.ax.text(1.55, -0.02, "worse", transform=cbar2.ax.transAxes, fontsize=6.8, ha="left", va="top")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    sync_to_overleaf(OUT_FIG, OVERLEAF_OUT)
    print(f"Saved figure to {OUT_FIG}")
    print(f"Synced {OVERLEAF_OUT}")


def main():
    plot_figure()


if __name__ == "__main__":
    main()
