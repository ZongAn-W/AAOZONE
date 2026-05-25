import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = ROOT / "模块消融实验" / "训练模型"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from phasewarp_module_ablation import (  # noqa: E402
    ACTIVE_UVST_SUBSET,
    build_grid_dataloaders,
    load_aligned_cube,
)
from visualize_phasewarp_input_channels import (  # noqa: E402
    PHASE_LABELS,
    RAW_LABELS,
    load_frontend_from_checkpoint,
)


VARS = ("U", "V", "S", "T")


def make_bins(bin_width):
    if 360 % bin_width != 0:
        raise ValueError("--bin-width must divide 360 exactly.")
    n_bins = 360 // bin_width
    edges = np.linspace(0.0, 360.0, n_bins + 1, dtype=np.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def collect_binned_trajectories(loader, frontend, time_index, bin_width):
    _, centers = make_bins(bin_width)
    n_bins = len(centers)

    raw_sum = np.zeros((n_bins, len(RAW_LABELS)), dtype=np.float64)
    phase_sum = np.zeros((n_bins, len(PHASE_LABELS)), dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    with torch.no_grad():
        for xb, lsb, _ in loader:
            phase = frontend(xb, lsb)
            raw_t = xb[:, time_index].cpu().numpy()
            phase_t = phase[:, time_index].cpu().numpy()
            ls = (lsb[:, time_index] % 360.0).cpu().numpy()

            raw_mean = np.nanmean(raw_t, axis=(2, 3))
            phase_mean = np.nanmean(phase_t, axis=(2, 3))
            bin_ids = np.floor(ls / bin_width).astype(np.int64)
            bin_ids = np.clip(bin_ids, 0, n_bins - 1)

            for sample_idx, bin_id in enumerate(bin_ids):
                raw_sum[bin_id] += raw_mean[sample_idx]
                phase_sum[bin_id] += phase_mean[sample_idx]
                counts[bin_id] += 1

    valid = counts > 0
    raw_binned = np.full_like(raw_sum, np.nan, dtype=np.float64)
    phase_binned = np.full_like(phase_sum, np.nan, dtype=np.float64)
    raw_binned[valid] = raw_sum[valid] / counts[valid, None]
    phase_binned[valid] = phase_sum[valid] / counts[valid, None]
    return centers, counts, raw_binned, phase_binned


def padded_limits(values, pad=0.12):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        return lo - 0.1, hi + 0.1
    span = hi - lo
    return lo - pad * span, hi + pad * span


def loop_area(x, y):
    points = np.column_stack([x, y])
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        return np.nan
    x0, y0 = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    return float(0.5 * abs(np.sum(x0 * y1 - y0 * x1)))


def plot_trajectory_panel(ax, x, y, ls_centers, title, xlabel, ylabel, xlim=None, ylim=None):
    valid = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x)[valid]
    y = np.asarray(y)[valid]
    ls_centers = np.asarray(ls_centers)[valid]

    cmap = "twilight_shifted"
    norm = Normalize(vmin=0, vmax=360)
    if len(x) >= 2:
        points = np.column_stack([x, y])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        wrap_segment = np.array([[points[-1], points[0]]])
        segments = np.concatenate([segments, wrap_segment], axis=0)
        colors = np.concatenate([ls_centers[:-1], [ls_centers[-1]]])
        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=2.0, alpha=0.84)
        lc.set_array(colors)
        ax.add_collection(lc)

        arrow_step = max(1, len(points) // 8)
        for idx in range(0, len(points) - 1, arrow_step):
            ax.annotate(
                "",
                xy=points[idx + 1],
                xytext=points[idx],
                arrowprops=dict(arrowstyle="->", lw=0.8, color="black", alpha=0.55),
            )
    else:
        lc = None

    sc = ax.scatter(
        x,
        y,
        c=ls_centers,
        s=28,
        cmap=cmap,
        norm=norm,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    if len(x):
        ax.scatter(x[0], y[0], s=75, marker="*", color="black", edgecolors="white", linewidths=0.4, zorder=4)
        ax.text(x[0], y[0], " 0", fontsize=7, va="center", ha="left")

    area = loop_area(x, y)
    ax.set_title(f"{title}\nloop area={area:.4g}", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, linewidth=0.4, alpha=0.25)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    return lc or sc, area


def plot_raw(path, centers, raw_binned, counts, bin_width):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.8), dpi=240, constrained_layout=True)
    axes = axes.ravel()
    fig.suptitle(f"Raw Low-dimensional Seasonal Trajectories | Ls bin={bin_width} deg", fontsize=12)

    x = raw_binned[:, RAW_LABELS.index("O3")]
    xlim = padded_limits(x)
    mappable = None
    metrics = []
    for ax, var in zip(axes, VARS):
        y = raw_binned[:, RAW_LABELS.index(var)]
        mappable, area = plot_trajectory_panel(
            ax,
            x,
            y,
            centers,
            title=f"Raw O3 vs Raw {var}",
            xlabel="Raw O3 global mean",
            ylabel=f"Raw {var} global mean",
            xlim=xlim,
            ylim=padded_limits(y),
        )
        metrics.append(("raw", var, "raw", area))

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.045, pad=0.055)
    cbar.set_label("Ls bin center (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return metrics


def plot_phase(path, centers, phase_binned, counts, bin_width):
    fig, axes = plt.subplots(4, 2, figsize=(11.2, 14.8), dpi=240, constrained_layout=True)
    axes = axes.ravel()
    fig.suptitle(f"PhaseWarp Low-dimensional Seasonal Trajectories | Ls bin={bin_width} deg", fontsize=12)

    x = phase_binned[:, PHASE_LABELS.index("O3_fused")]
    xlim = padded_limits(x)
    mappable = None
    metrics = []
    idx = 0
    for var in VARS:
        for branch in ("sin", "cos"):
            label = f"{var}_{branch}"
            y = phase_binned[:, PHASE_LABELS.index(label)]
            mappable, area = plot_trajectory_panel(
                axes[idx],
                x,
                y,
                centers,
                title=f"O3_fused vs {label}",
                xlabel="O3_fused global mean",
                ylabel=f"{label} global mean",
                xlim=xlim,
                ylim=padded_limits(y),
            )
            metrics.append(("phasewarp", var, branch, area))
            idx += 1

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.035, pad=0.04)
    cbar.set_label("Ls bin center (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return metrics


def plot_grouped(path, centers, raw_binned, phase_binned, counts, bin_width):
    fig, axes = plt.subplots(4, 3, figsize=(15.4, 14.2), dpi=240, constrained_layout=True)
    fig.suptitle(f"Raw vs PhaseWarp Low-dimensional Seasonal Trajectories | Ls bin={bin_width} deg", fontsize=12)

    mappable = None
    metrics = []
    for row, var in enumerate(VARS):
        raw_x = raw_binned[:, RAW_LABELS.index("O3")]
        raw_y = raw_binned[:, RAW_LABELS.index(var)]
        phase_x = phase_binned[:, PHASE_LABELS.index("O3_fused")]
        sin_y = phase_binned[:, PHASE_LABELS.index(f"{var}_sin")]
        cos_y = phase_binned[:, PHASE_LABELS.index(f"{var}_cos")]

        mappable, area = plot_trajectory_panel(
            axes[row, 0],
            raw_x,
            raw_y,
            centers,
            title=f"Raw O3 vs Raw {var}",
            xlabel="Raw O3",
            ylabel=f"Raw {var}",
            xlim=padded_limits(raw_x),
            ylim=padded_limits(raw_y),
        )
        metrics.append(("grouped_raw", var, "raw", area))

        phase_xlim = padded_limits(phase_x)
        phase_ylim = padded_limits(np.concatenate([sin_y, cos_y]))
        mappable, area = plot_trajectory_panel(
            axes[row, 1],
            phase_x,
            sin_y,
            centers,
            title=f"O3_fused vs {var}_sin",
            xlabel="O3_fused",
            ylabel=f"{var}_sin",
            xlim=phase_xlim,
            ylim=phase_ylim,
        )
        metrics.append(("grouped_phasewarp", var, "sin", area))

        mappable, area = plot_trajectory_panel(
            axes[row, 2],
            phase_x,
            cos_y,
            centers,
            title=f"O3_fused vs {var}_cos",
            xlabel="O3_fused",
            ylabel=f"{var}_cos",
            xlim=phase_xlim,
            ylim=phase_ylim,
        )
        metrics.append(("grouped_phasewarp", var, "cos", area))

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.035, pad=0.04)
    cbar.set_label("Ls bin center (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return metrics


def save_metrics(path, centers, counts, metrics):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "variable", "branch", "loop_area"])
        writer.writerows(metrics)

    count_path = path.with_name(path.stem + "_bin_counts.csv")
    with count_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ls_bin_center", "sequence_count"])
        for center, count in zip(centers, counts):
            writer.writerow([f"{center:.3f}", int(count)])
    return count_path


def main():
    parser = argparse.ArgumentParser(
        description="Plot Ls-ordered low-dimensional O3-environment seasonal trajectories before and after PhaseWarp."
    )
    parser.add_argument("--time-index", type=int, default=2, help="Input-window time index to analyze, 0-based.")
    parser.add_argument("--bin-width", type=int, default=10, help="Ls bin width in degrees.")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "模块消融实验" / "训练结果" / "predrnnv2_moduleablation_phasewarp_full.pth",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "figures" / "phasewarp_input_channels",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feature_cubes, y_raw, ls_raw = load_aligned_cube(str(ROOT))
    lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]
    train_loader, test_loader, _, _, _ = build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=ACTIVE_UVST_SUBSET,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
    )

    from torch.utils.data import ConcatDataset, DataLoader

    all_loader = DataLoader(
        ConcatDataset([train_loader.dataset, test_loader.dataset]),
        batch_size=args.batch_size,
        shuffle=False,
    )

    frontend = load_frontend_from_checkpoint(lat_size, lon_size, args.checkpoint)
    centers, counts, raw_binned, phase_binned = collect_binned_trajectories(
        all_loader,
        frontend,
        time_index=args.time_index,
        bin_width=args.bin_width,
    )

    stem = f"all_ls_t{args.time_index:02d}_bin{args.bin_width:02d}"
    raw_path = args.out_dir / f"o3_environment_ls_trajectory_raw_{stem}.png"
    phase_path = args.out_dir / f"o3_environment_ls_trajectory_phasewarp_{stem}.png"
    grouped_path = args.out_dir / f"o3_environment_ls_trajectory_raw_vs_phasewarp_{stem}.png"
    metrics_path = args.out_dir / f"o3_environment_ls_trajectory_metrics_{stem}.csv"

    metrics = []
    metrics.extend(plot_raw(raw_path, centers, raw_binned, counts, args.bin_width))
    metrics.extend(plot_phase(phase_path, centers, phase_binned, counts, args.bin_width))
    metrics.extend(plot_grouped(grouped_path, centers, raw_binned, phase_binned, counts, args.bin_width))
    count_path = save_metrics(metrics_path, centers, counts, metrics)

    print(f"Ls bins: {len(centers)}")
    print(f"Non-empty bins: {int((counts > 0).sum())}")
    print(f"Total sequence samples: {int(counts.sum())}")
    print(f"Saved raw trajectory: {raw_path}")
    print(f"Saved PhaseWarp trajectory: {phase_path}")
    print(f"Saved grouped trajectory: {grouped_path}")
    print(f"Saved loop-area metrics: {metrics_path}")
    print(f"Saved bin counts: {count_path}")


if __name__ == "__main__":
    main()
