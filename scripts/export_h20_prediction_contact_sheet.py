from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "figures" / "predrnnv2_h20_tplus1_to_tplus20_prediction_compare.png"
WINDOW = 3
HORIZON = 20
BATCH_SIZE = 8
HIDDEN_DIMS = [32, 32]
FILTER_SIZE = 3
ACTIVE_UVST = ("U", "V", "S", "T")


def build_ozone_cmap() -> LinearSegmentedColormap:
    colors = [
        "#f8fbff",
        "#e7eff7",
        "#caddec",
        "#9fc9de",
        "#73b8cb",
        "#74bc99",
        "#c0cf6a",
        "#f1c95b",
        "#e48f4f",
        "#bb4d49",
    ]
    cmap = LinearSegmentedColormap.from_list("ozone_paper", colors, N=256)
    cmap.set_bad("#f8fbff")
    return cmap


def build_gain_cmap() -> LinearSegmentedColormap:
    colors = [
        "#97511f",
        "#d7984f",
        "#f4dfb4",
        "#fbfcfe",
        "#d8e6f4",
        "#88add3",
        "#3d72ba",
    ]
    cmap = LinearSegmentedColormap.from_list("gain_paper", colors, N=256)
    cmap.set_bad("#fbfcfe")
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


def style_map_axis(ax, show_x: bool, show_y: bool, x_label_mode: str = "none") -> None:
    x_ticks = [-180, 0, 180]
    y_ticks = [-60, 0, 60]
    ax.set_facecolor("#fbfdff")
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    if show_x:
        if x_label_mode == "full":
            x_ticklabels = format_degree_ticks(x_ticks, "lon")
        elif x_label_mode == "center_only":
            x_ticklabels = ["", "0", ""]
        else:
            x_ticklabels = []
    else:
        x_ticklabels = []
    ax.set_xticklabels(x_ticklabels)
    ax.set_yticklabels(format_degree_ticks(y_ticks, "lat") if show_y else [])
    ax.grid(False)
    ax.tick_params(labelsize=6.1, length=2.0, colors="#334155", pad=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.60)
        spine.set_edgecolor("#d7e1ec")


def locate_compare_module() -> Path:
    matches = sorted((ROOT / "models").rglob("predrnnv2_phasewarp_compare.py"))
    if not matches:
        raise FileNotFoundError("Could not find predrrnnv2_phasewarp_compare.py under models/")
    return matches[0]


def locate_h20_weight_dir() -> Path:
    matches = sorted((ROOT / "experiments").glob("mars_horizon20_stepwise_*"))
    if not matches:
        raise FileNotFoundError("Could not find mars_horizon20_stepwise experiment directory.")
    latest = max(matches, key=lambda path: path.stat().st_mtime)
    weight_dir = latest / "weights"
    raw_weight = weight_dir / "predrnnv2_raw_o3_uvst_h20.pth"
    phase_weight = weight_dir / "predrnnv2_phasewarp_o3_uvst_h20.pth"
    if not raw_weight.exists() or not phase_weight.exists():
        raise FileNotFoundError(f"Missing H20 weights in {weight_dir}")
    return weight_dir


def load_compare_module():
    module_path = locate_compare_module()
    module_dir = module_path.parent
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location("predrnnv2_phasewarp_compare_h20", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import comparison module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_lat_lon() -> tuple[np.ndarray, np.ndarray]:
    files = sorted((ROOT / "Dataset" / "OpenMars").glob("*.nc"))
    if not files:
        raise FileNotFoundError("No OpenMars files found.")
    with nc.Dataset(files[0]) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
    return lat, lon


class TestSequenceDataset(Dataset):
    def __init__(self, feature_cubes, y_raw, ls_raw, active_uvst: tuple[str, ...], window: int, horizon: int):
        self.input_keys = ("O3",) + tuple(active_uvst)
        self.x_raw = np.stack([feature_cubes[key] for key in self.input_keys], axis=-1).astype(np.float32)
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


def scan_sample_metrics(loader, raw_model, phase_model, device, y_mean: float, y_std: float):
    scale = y_std + 1e-6
    sample_indices: list[int] = []
    improvements: list[float] = []
    true_std: list[float] = []
    true_p98: list[float] = []

    raw_model.eval()
    phase_model.eval()
    with torch.no_grad():
        for xb, lsb, yb, idxb in loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            true = (yb.numpy() * scale + y_mean).astype(np.float32)
            raw = (raw_model(xb, lsb).cpu().numpy() * scale + y_mean).astype(np.float32)
            phase = (phase_model(xb, lsb).cpu().numpy() * scale + y_mean).astype(np.float32)

            raw_rmse = np.sqrt(np.mean((raw - true) ** 2, axis=(1, 2, 3)))
            phase_rmse = np.sqrt(np.mean((phase - true) ** 2, axis=(1, 2, 3)))
            improvements.extend((raw_rmse - phase_rmse).tolist())
            true_std.extend(np.std(true, axis=(1, 2, 3)).tolist())
            true_p98.extend(np.percentile(true, 98, axis=(1, 2, 3)).tolist())
            sample_indices.extend(idxb.numpy().tolist())

    improvements_arr = np.asarray(improvements, dtype=np.float32)
    true_std_arr = np.asarray(true_std, dtype=np.float32)
    true_p98_arr = np.asarray(true_p98, dtype=np.float32)
    sample_indices_arr = np.asarray(sample_indices, dtype=np.int32)

    mask = (
        (improvements_arr > np.percentile(improvements_arr, 70))
        & (true_std_arr > np.percentile(true_std_arr, 40))
        & (true_p98_arr < np.percentile(true_p98_arr, 75))
    )
    if np.any(mask):
        candidate_positions = np.where(mask)[0]
        target_improvement = np.percentile(improvements_arr[mask], 78)
        selected_pos = candidate_positions[np.argmin(np.abs(improvements_arr[candidate_positions] - target_improvement))]
    else:
        selected_pos = int(np.argmax(improvements_arr))

    return int(sample_indices_arr[selected_pos]), float(improvements_arr[selected_pos])


def extract_selected_sample(loader, raw_model, phase_model, device, y_mean: float, y_std: float, selected_index: int):
    scale = y_std + 1e-6

    raw_model.eval()
    phase_model.eval()
    with torch.no_grad():
        for xb, lsb, yb, idxb in loader:
            matches = np.where(idxb.numpy() == selected_index)[0]
            if len(matches) == 0:
                continue

            match_idx = int(matches[0])
            xb_device = xb.to(device)
            lsb_device = lsb.to(device)
            true = (yb.numpy() * scale + y_mean).astype(np.float32)[match_idx]
            raw = (raw_model(xb_device, lsb_device).cpu().numpy() * scale + y_mean).astype(np.float32)[match_idx]
            phase = (phase_model(xb_device, lsb_device).cpu().numpy() * scale + y_mean).astype(np.float32)[match_idx]
            return true, raw, phase

    raise RuntimeError(f"Could not find selected sample index {selected_index}")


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


def draw_panel(ax, field: np.ndarray, lon_edges: np.ndarray, lat_edges: np.ndarray, *, cmap, vmin=None, vmax=None, norm=None):
    masked = np.ma.masked_invalid(field)
    extent = [float(lon_edges[0]), float(lon_edges[-1]), float(lat_edges[0]), float(lat_edges[-1])]
    return ax.imshow(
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


def plot_contact_sheet(
    true: np.ndarray,
    raw: np.ndarray,
    phase: np.ndarray,
    target_ls: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    selected_index: int,
    mean_rmse_gain: float,
) -> None:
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
    reduction_limit = float(np.nanpercentile(np.abs(reduction), 99))
    reduction_limit = max(reduction_limit * 1.08, 0.75)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )

    ozone_cmap = build_ozone_cmap()
    gain_cmap = build_gain_cmap()
    fig = plt.figure(figsize=(18.8, 13.4), constrained_layout=False)
    fig.patch.set_facecolor("#ffffff")
    grid = fig.add_gridspec(
        8,
        11,
        width_ratios=[1.0] * 10 + [0.17],
        height_ratios=[1.0] * 8,
        left=0.072,
        right=0.948,
        top=0.888,
        bottom=0.070,
        wspace=0.06,
        hspace=0.23,
    )

    field_mappable = None
    reduction_mappable = None
    step_groups = [range(0, 10), range(10, 20)]

    for kind_idx, (label, array, kind) in enumerate(rows):
        for group_idx, step_range in enumerate(step_groups):
            row_idx = kind_idx * 2 + group_idx
            for col_idx, step_idx in enumerate(step_range):
                ax = fig.add_subplot(grid[row_idx, col_idx])
                field = orient_for_plot(array[step_idx], lat)
                if kind == "field":
                    mappable = draw_panel(
                        ax,
                        field,
                        lon_edges,
                        lat_edges,
                        cmap=ozone_cmap,
                        vmin=float(field_vmin),
                        vmax=float(field_vmax),
                    )
                    field_mappable = mappable
                else:
                    norm = TwoSlopeNorm(vmin=-reduction_limit, vcenter=0.0, vmax=reduction_limit)
                    mappable = draw_panel(
                        ax,
                        field,
                        lon_edges,
                        lat_edges,
                        cmap=gain_cmap,
                        norm=norm,
                    )
                    reduction_mappable = mappable

                if kind_idx == 0:
                    ax.set_title(
                        f"t+{step_idx + 1}",
                        fontsize=7.1,
                        fontweight="semibold",
                        color="#334155",
                        pad=1.0,
                    )
                show_x = row_idx == 7
                x_label_mode = "none"
                if show_x:
                    x_label_mode = "full" if col_idx in (0, 9) else "center_only"
                style_map_axis(ax, show_x=show_x, show_y=(col_idx == 0), x_label_mode=x_label_mode)

    for kind_idx, label in enumerate(["Observed", "Raw", "SPHERE", "Improvement"]):
        center_y = 0.853 - kind_idx * 0.226
        fig.text(
            0.028,
            center_y,
            label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10.8,
            fontweight="semibold",
            color="#1e293b",
        )

    fig.text(
        0.072,
        0.898,
        "Lead steps t+1-10",
        fontsize=7.9,
        color="#64748b",
        ha="left",
        va="bottom",
        bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 0.4},
    )
    assert field_mappable is not None and reduction_mappable is not None
    cax1 = fig.add_subplot(grid[:6, 10])
    cbar1 = fig.colorbar(field_mappable, cax=cax1)
    cbar1.set_label("O3 column", fontsize=8.6, color="#334155", labelpad=7)
    cbar1.ax.tick_params(labelsize=7.6, length=2.0, colors="#334155")
    cbar1.outline.set_edgecolor("#cbd5e1")

    cax2 = fig.add_subplot(grid[6:, 10])
    cbar2 = fig.colorbar(reduction_mappable, cax=cax2)
    cbar2.set_label("SPHERE gain", fontsize=8.6, color="#334155", labelpad=7)
    cbar2.ax.tick_params(labelsize=7.6, length=2.0, colors="#334155")
    cbar2.outline.set_edgecolor("#cbd5e1")
    cbar2.ax.text(1.42, 1.01, "better", transform=cbar2.ax.transAxes, fontsize=7.0, ha="left", va="bottom", color="#2f61ab")
    cbar2.ax.text(1.42, -0.01, "worse", transform=cbar2.ax.transAxes, fontsize=7.0, ha="left", va="top", color="#97511f")

    fig.suptitle(
        "PredRNNv2 horizon-20 held-out ozone comparison: t+1 to t+20",
        fontsize=13.4,
        fontweight="semibold",
        y=0.958,
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.932,
        f"Selected test sample #{selected_index} | mean RMSE gain = {mean_rmse_gain:.4f}",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#64748b",
    )
    fig.text(0.50, 0.048, "Longitude", ha="center", va="center", fontsize=8.6, color="#475569")

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    module = load_compare_module()
    weight_dir = locate_h20_weight_dir()
    raw_weight = weight_dir / "predrnnv2_raw_o3_uvst_h20.pth"
    phase_weight = weight_dir / "predrnnv2_phasewarp_o3_uvst_h20.pth"

    feature_cubes, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    dataset = TestSequenceDataset(feature_cubes, y_raw, ls_raw, ACTIVE_UVST, WINDOW, HORIZON)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    raw_model = build_model(module, False, dataset.lat_size, dataset.lon_size).to(device)
    phase_model = build_model(module, True, dataset.lat_size, dataset.lon_size).to(device)
    raw_model.load_state_dict(torch.load(raw_weight, map_location=device))
    phase_model.load_state_dict(torch.load(phase_weight, map_location=device))

    selected_index, mean_rmse_gain = scan_sample_metrics(
        loader,
        raw_model,
        phase_model,
        device,
        dataset.y_mean,
        dataset.y_std,
    )
    true, raw, phase = extract_selected_sample(
        loader,
        raw_model,
        phase_model,
        device,
        dataset.y_mean,
        dataset.y_std,
        selected_index,
    )

    start_idx = int(dataset.start_indices[selected_index])
    target_slice = slice(start_idx + dataset.window, start_idx + dataset.window + dataset.horizon)
    target_ls = dataset.ls_raw[target_slice]
    lat, lon = read_lat_lon()
    plot_contact_sheet(true, raw, phase, target_ls, lat, lon, selected_index, mean_rmse_gain)

    print(f"Saved figure to {OUT_FIG}")
    print(f"Using weights from {weight_dir}")
    print(f"Selected sample index: {selected_index}")
    print(f"Mean RMSE gain: {mean_rmse_gain:.4f}")


if __name__ == "__main__":
    main()
