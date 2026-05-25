"""Visualize trained PhaseWarp front-end parameters only.

This script ignores the downstream PredRNNv2 backbone and extracts parameters
whose state_dict keys start with ``phase_warp.``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO / "figures" / "phasewarp_parameters"

DEFAULT_WEIGHTS = {
    "earth_global_uvst": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "results"
    / "predrnnv2_phasewarp_merra2_o3_uvst.pth",
    "earth_region_global_uvst": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_194905_regional_full_10ep"
    / "global"
    / "results"
    / "predrnnv2_phasewarp_merra2_global_o3_uvst.pth",
    "earth_region_equatorial_uvst": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_194905_regional_full_10ep"
    / "equatorial"
    / "results"
    / "predrnnv2_phasewarp_merra2_equatorial_o3_uvst.pth",
    "earth_region_nh_mid_uvst": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_194905_regional_full_10ep"
    / "nh_mid"
    / "results"
    / "predrnnv2_phasewarp_merra2_nh_mid_o3_uvst.pth",
    "earth_region_sh_mid_uvst": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_194905_regional_full_10ep"
    / "sh_mid"
    / "results"
    / "predrnnv2_phasewarp_merra2_sh_mid_o3_uvst.pth",
    "earth_region_global_s": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200335_regional_Sonly_10ep"
    / "global"
    / "results"
    / "predrnnv2_phasewarp_merra2_global_o3_s.pth",
    "earth_region_equatorial_s": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200335_regional_Sonly_10ep"
    / "equatorial"
    / "results"
    / "predrnnv2_phasewarp_merra2_equatorial_o3_s.pth",
    "earth_region_nh_mid_s": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200335_regional_Sonly_10ep"
    / "nh_mid"
    / "results"
    / "predrnnv2_phasewarp_merra2_nh_mid_o3_s.pth",
    "earth_region_sh_mid_s": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200335_regional_Sonly_10ep"
    / "sh_mid"
    / "results"
    / "predrnnv2_phasewarp_merra2_sh_mid_o3_s.pth",
    "earth_region_global_t": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200824_regional_Tonly_10ep"
    / "global"
    / "results"
    / "predrnnv2_phasewarp_merra2_global_o3_t.pth",
    "earth_region_equatorial_t": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200824_regional_Tonly_10ep"
    / "equatorial"
    / "results"
    / "predrnnv2_phasewarp_merra2_equatorial_o3_t.pth",
    "earth_region_nh_mid_t": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200824_regional_Tonly_10ep"
    / "nh_mid"
    / "results"
    / "predrnnv2_phasewarp_merra2_nh_mid_o3_t.pth",
    "earth_region_sh_mid_t": REPO
    / "merra数据集实验"
    / "earth_merra2"
    / "regional_hysteresis"
    / "regional_hysteresis_20260508_200824_regional_Tonly_10ep"
    / "sh_mid"
    / "results"
    / "predrnnv2_phasewarp_merra2_sh_mid_o3_t.pth",
}

CHANNEL_LABELS = {
    "o3": "O3",
    "u": "U",
    "v": "V",
    "f": "S",
    "t": "T",
}


@dataclass(frozen=True)
class ParamRecord:
    model: str
    key: str
    channel: str
    family: str
    mean: float
    std: float
    mean_abs: float
    rms: float
    min_value: float
    max_value: float
    shape: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize PhaseWarp module parameters.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--weights",
        nargs="*",
        help="Optional entries label=path. If omitted, known MERRA-2 PhaseWarp weights are used.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def parse_weight_entries(entries: list[str] | None) -> dict[str, Path]:
    if not entries:
        return {label: path for label, path in DEFAULT_WEIGHTS.items() if path.exists()}
    parsed: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected label=path, got {entry!r}")
        label, raw_path = entry.split("=", 1)
        parsed[label] = Path(raw_path)
    return parsed


def load_phasewarp_state(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    phase_state = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("phase_warp.") and torch.is_tensor(value):
            phase_state[key] = value.detach().cpu().numpy().squeeze()
    if not phase_state:
        raise ValueError(f"No phase_warp.* tensors found in {path}")
    return phase_state


def split_key(key: str) -> tuple[str, str]:
    name = key.replace("phase_warp.", "")
    family, suffix = name.split("_", 1)
    return CHANNEL_LABELS.get(suffix, suffix.upper()), family


def records_for_model(label: str, state: dict[str, np.ndarray]) -> list[ParamRecord]:
    records = []
    for key, arr in sorted(state.items()):
        channel, family = split_key(key)
        flat = np.asarray(arr, dtype=np.float64).ravel()
        records.append(
            ParamRecord(
                model=label,
                key=key,
                channel=channel,
                family=family,
                mean=float(np.mean(flat)),
                std=float(np.std(flat)),
                mean_abs=float(np.mean(np.abs(flat))),
                rms=float(np.sqrt(np.mean(flat * flat))),
                min_value=float(np.min(flat)),
                max_value=float(np.max(flat)),
                shape="x".join(str(x) for x in np.asarray(arr).shape),
            )
        )
    return records


def write_records(records: list[ParamRecord], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ParamRecord.__dataclass_fields__))
        writer.writeheader()
        for record in records:
            writer.writerow(record.__dict__)


def plot_model_family_summary(records: list[ParamRecord], out_path: Path, dpi: int) -> None:
    models = sorted({r.model for r in records})
    families = ["w1", "w2", "b1", "b2", "k1", "k2"]
    data = np.full((len(models), len(families)), np.nan)
    for i, model in enumerate(models):
        for j, family in enumerate(families):
            vals = [r.mean_abs for r in records if r.model == model and r.family == family]
            if vals:
                data[i, j] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.38 * len(models))))
    im = ax.imshow(data, aspect="auto", cmap="magma")
    ax.set_xticks(np.arange(len(families)), families)
    ax.set_yticks(np.arange(len(models)), models, fontsize=7)
    ax.set_title("PhaseWarp parameter magnitude by parameter family", weight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Mean absolute value")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=6, color="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_channel_summary(records: list[ParamRecord], out_path: Path, dpi: int) -> None:
    models = sorted({r.model for r in records})
    channels = ["O3", "U", "V", "S", "T"]
    data = np.full((len(models), len(channels)), np.nan)
    for i, model in enumerate(models):
        for j, channel in enumerate(channels):
            vals = [r.mean_abs for r in records if r.model == model and r.channel == channel]
            if vals:
                data[i, j] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.38 * len(models))))
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(channels)), channels)
    ax.set_yticks(np.arange(len(models)), models, fontsize=7)
    ax.set_title("PhaseWarp parameter magnitude by channel", weight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Mean absolute value")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=6, color="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_spatial_maps(label: str, state: dict[str, np.ndarray], out_dir: Path, dpi: int) -> None:
    chosen = [
        "phase_warp.w1_o3",
        "phase_warp.k1_o3",
        "phase_warp.w1_f",
        "phase_warp.k1_f",
        "phase_warp.w1_t",
        "phase_warp.k1_t",
    ]
    available = [key for key in chosen if key in state and np.asarray(state[key]).ndim == 2]
    if not available:
        return
    ncols = 3
    nrows = int(np.ceil(len(available) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 3.0 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, key in zip(axes.ravel(), available):
        arr = np.asarray(state[key], dtype=np.float64)
        vmax = np.nanpercentile(np.abs(arr), 98)
        vmax = max(vmax, 1e-6)
        im = ax.imshow(arr, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(key.replace("phase_warp.", ""), fontsize=9, weight="bold")
        ax.axis("on")
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"PhaseWarp spatial parameter maps: {label}", weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / f"{label}_spatial_maps.png", dpi=dpi)
    plt.close(fig)


def plot_distributions(label: str, state: dict[str, np.ndarray], out_dir: Path, dpi: int) -> None:
    groups = {"w": [], "b": [], "k": []}
    for key, arr in state.items():
        name = key.replace("phase_warp.", "")
        first = name[0]
        if first in groups:
            groups[first].extend(np.asarray(arr, dtype=np.float64).ravel())

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2))
    titles = {"w": "Amplitude weights (w)", "b": "Phase offsets (b)", "k": "Warp strengths (k)"}
    colors = {"w": "#2f6f9f", "b": "#9f5f2f", "k": "#5a4ba3"}
    for ax, key in zip(axes, ["w", "b", "k"]):
        values = np.asarray(groups[key], dtype=np.float64)
        ax.hist(values, bins=45, color=colors[key], alpha=0.82)
        ax.axvline(np.mean(values), color="#111111", linewidth=1.1, linestyle="--")
        ax.set_title(titles[key], fontsize=10, weight="bold")
        ax.set_xlabel("Parameter value")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25)
    fig.suptitle(f"PhaseWarp parameter distributions: {label}", weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / f"{label}_parameter_distributions.png", dpi=dpi)
    plt.close(fig)


def parameter_map(state: dict[str, np.ndarray], key: str, init_value: float = 0.0, use_tanh: bool = False) -> np.ndarray | None:
    if key not in state:
        return None
    arr = np.asarray(state[key], dtype=np.float64)
    if arr.ndim != 2:
        return None
    if use_tanh:
        return np.tanh(arr)
    return arr - init_value


def plot_grid_delta_panel(label: str, state: dict[str, np.ndarray], out_dir: Path, dpi: int) -> None:
    channel_suffixes = [("O3", "o3"), ("U", "u"), ("V", "v"), ("S", "f"), ("T", "t")]
    columns = [
        ("sin amp\nDelta w1", "w1", 1.0, False),
        ("cos amp\nDelta w2", "w2", 1.0, False),
        ("sin phase\nb1", "b1", 0.0, False),
        ("cos phase\nb2", "b2", 0.0, False),
        ("sin warp\ntanh(k1)", "k1", 0.0, True),
        ("cos warp\ntanh(k2)", "k2", 0.0, True),
    ]

    maps: list[list[np.ndarray | None]] = []
    values_for_scale: list[np.ndarray] = []
    for channel, suffix in channel_suffixes:
        row = []
        for _, prefix, init, use_tanh in columns:
            if channel == "O3" and prefix in {"w2", "b2", "k2"}:
                arr = None
            else:
                init_value = 0.0 if channel == "O3" and prefix == "w1" else init
                arr = parameter_map(state, f"phase_warp.{prefix}_{suffix}", init_value, use_tanh)
            row.append(arr)
            if arr is not None:
                values_for_scale.append(arr.ravel())
        maps.append(row)

    if not values_for_scale:
        return
    pooled = np.concatenate(values_for_scale)
    vmax = float(np.nanpercentile(np.abs(pooled), 98))
    vmax = max(vmax, 1e-6)

    fig, axes = plt.subplots(
        len(channel_suffixes),
        len(columns),
        figsize=(15.5, 10.0),
        squeeze=False,
    )
    for i, (channel, _) in enumerate(channel_suffixes):
        for j, (column_title, _, _, _) in enumerate(columns):
            ax = axes[i, j]
            arr = maps[i][j]
            if i == 0:
                ax.set_title(column_title, fontsize=9, weight="bold")
            if j == 0:
                ax.set_ylabel(channel, fontsize=10, weight="bold")
            if arr is None:
                ax.set_facecolor("#f2f2f2")
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            im = ax.imshow(arr, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.tick_params(labelsize=5)
            ax.set_xticks([])
            ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.012)
    cbar.set_label("Learned change from initialization / bounded warp", fontsize=9)
    fig.suptitle(
        f"Per-grid PhaseWarp learned parameters: {label}",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Each pixel is one spatial grid cell. Amplitude maps show Delta w from initialization; warp maps show tanh(k), the bounded phase-warp strength used in forward pass.",
        ha="center",
        fontsize=8.5,
    )
    fig.savefig(out_dir / f"{label}_per_grid_delta_maps.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = parse_weight_entries(args.weights)
    if not weights:
        raise RuntimeError("No weight files found.")

    all_records: list[ParamRecord] = []
    loaded: dict[str, dict[str, np.ndarray]] = {}
    for label, path in weights.items():
        state = load_phasewarp_state(path)
        loaded[label] = state
        all_records.extend(records_for_model(label, state))
        plot_spatial_maps(label, state, out_dir, args.dpi)
        plot_distributions(label, state, out_dir, args.dpi)
        plot_grid_delta_panel(label, state, out_dir, args.dpi)

    write_records(all_records, out_dir / "phasewarp_parameter_stats.csv")
    plot_model_family_summary(all_records, out_dir / "01_phasewarp_parameter_family_magnitude.png", args.dpi)
    plot_channel_summary(all_records, out_dir / "02_phasewarp_channel_magnitude.png", args.dpi)

    with (out_dir / "phasewarp_parameter_sources.txt").open("w", encoding="utf-8") as handle:
        for label, path in weights.items():
            handle.write(f"{label}\t{path}\n")

    print(f"Saved PhaseWarp parameter visualizations to: {out_dir}")
    print(f"Models visualized: {len(loaded)}")


if __name__ == "__main__":
    main()
