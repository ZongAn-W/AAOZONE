import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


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


def robust_limits(x, low=0.5, high=99.5, pad=0.05):
    x = np.asarray(x, dtype=np.float32)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(x, [low, high])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        center = float(np.nanmean(x)) if x.size else 0.0
        return center - 1.0, center + 1.0
    span = hi - lo
    return float(lo - pad * span), float(hi + pad * span)


def collect_sampled_points(loader, frontend, time_index, points_per_sample, seed):
    rng = np.random.default_rng(seed)
    raw_points = {var: {"x": [], "y": [], "ls": []} for var in VARS}
    phase_points = {}
    for var in VARS:
        for branch in ("sin", "cos"):
            phase_points[f"{var}_{branch}"] = {"x": [], "y": [], "ls": []}

    total_samples = 0
    total_grid_points = 0
    with torch.no_grad():
        for xb, lsb, _ in loader:
            phase = frontend(xb, lsb)
            raw = xb[:, time_index].cpu().numpy()  # [B, C, H, W]
            mod = phase[:, time_index].cpu().numpy()
            ls = (lsb[:, time_index] % 360.0).cpu().numpy()

            batch_size, _, height, width = raw.shape
            flat_count = height * width
            take = min(points_per_sample, flat_count)
            total_samples += batch_size
            total_grid_points += batch_size * flat_count

            for sample_idx in range(batch_size):
                flat_indices = rng.choice(flat_count, size=take, replace=False)
                ls_values = np.full(take, ls[sample_idx], dtype=np.float32)

                raw_o3 = raw[sample_idx, RAW_LABELS.index("O3")].reshape(-1)[flat_indices]
                phase_o3 = mod[sample_idx, PHASE_LABELS.index("O3_fused")].reshape(-1)[flat_indices]

                for var in VARS:
                    raw_y = raw[sample_idx, RAW_LABELS.index(var)].reshape(-1)[flat_indices]
                    raw_points[var]["x"].append(raw_o3)
                    raw_points[var]["y"].append(raw_y)
                    raw_points[var]["ls"].append(ls_values)

                    for branch in ("sin", "cos"):
                        label = f"{var}_{branch}"
                        phase_y = mod[sample_idx, PHASE_LABELS.index(label)].reshape(-1)[flat_indices]
                        phase_points[label]["x"].append(phase_o3)
                        phase_points[label]["y"].append(phase_y)
                        phase_points[label]["ls"].append(ls_values)

    for bucket in list(raw_points.values()) + list(phase_points.values()):
        for key in ("x", "y", "ls"):
            bucket[key] = np.concatenate(bucket[key]).astype(np.float32)

    return raw_points, phase_points, total_samples, total_grid_points


def scatter_panel(ax, x, y, ls, title, xlabel, ylabel, xlim=None, ylim=None):
    sc = ax.scatter(
        x,
        y,
        c=ls,
        s=1.0,
        alpha=0.22,
        linewidths=0,
        cmap="twilight_shifted",
        vmin=0,
        vmax=360,
        rasterized=True,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, linewidth=0.4, alpha=0.22)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    return sc


def plot_raw(path, raw_points, total_samples, points_per_sample):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.0), dpi=220, constrained_layout=True)
    axes = axes.ravel()
    fig.suptitle(
        f"Raw O3-Environment Scatter over Full Ls Range | N={total_samples}, sampled {points_per_sample} grids/sample",
        fontsize=12,
    )

    all_x = np.concatenate([raw_points[var]["x"] for var in VARS])
    xlim = robust_limits(all_x)
    mappable = None
    for ax, var in zip(axes, VARS):
        bucket = raw_points[var]
        ylim = robust_limits(bucket["y"])
        mappable = scatter_panel(
            ax,
            bucket["x"],
            bucket["y"],
            bucket["ls"],
            title=f"Raw O3 vs Raw {var}",
            xlabel="Raw O3 (standardized)",
            ylabel=f"Raw {var} (standardized)",
            xlim=xlim,
            ylim=ylim,
        )

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.045, pad=0.08)
    cbar.set_label("Ls (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_phase(path, phase_points, total_samples, points_per_sample):
    fig, axes = plt.subplots(4, 2, figsize=(11.4, 15.2), dpi=220, constrained_layout=True)
    axes = axes.ravel()
    fig.suptitle(
        f"PhaseWarp O3_fused-Environment Branch Scatter over Full Ls Range | N={total_samples}, sampled {points_per_sample} grids/sample",
        fontsize=12,
    )

    all_x = np.concatenate([phase_points[f"{var}_{branch}"]["x"] for var in VARS for branch in ("sin", "cos")])
    xlim = robust_limits(all_x)
    mappable = None
    idx = 0
    for var in VARS:
        for branch in ("sin", "cos"):
            label = f"{var}_{branch}"
            bucket = phase_points[label]
            ylim = robust_limits(bucket["y"])
            mappable = scatter_panel(
                axes[idx],
                bucket["x"],
                bucket["y"],
                bucket["ls"],
                title=f"O3_fused vs {label}",
                xlabel="O3_fused (PhaseWarp)",
                ylabel=f"{label} (PhaseWarp)",
                xlim=xlim,
                ylim=ylim,
            )
            idx += 1

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.035, pad=0.055)
    cbar.set_label("Ls (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_grouped(path, raw_points, phase_points, total_samples, points_per_sample):
    fig, axes = plt.subplots(4, 3, figsize=(15.8, 16.2), dpi=220, constrained_layout=True)
    fig.suptitle(
        f"Raw vs PhaseWarp O3-Environment Scatter over Full Ls Range | N={total_samples}, sampled {points_per_sample} grids/sample",
        fontsize=12,
    )

    mappable = None
    for row, var in enumerate(VARS):
        raw_bucket = raw_points[var]
        sin_bucket = phase_points[f"{var}_sin"]
        cos_bucket = phase_points[f"{var}_cos"]
        raw_xlim = robust_limits(raw_bucket["x"])
        phase_xlim = robust_limits(np.concatenate([sin_bucket["x"], cos_bucket["x"]]))
        raw_ylim = robust_limits(raw_bucket["y"])
        phase_ylim = robust_limits(np.concatenate([sin_bucket["y"], cos_bucket["y"]]))

        mappable = scatter_panel(
            axes[row, 0],
            raw_bucket["x"],
            raw_bucket["y"],
            raw_bucket["ls"],
            title=f"Raw O3 vs Raw {var}",
            xlabel="Raw O3",
            ylabel=f"Raw {var}",
            xlim=raw_xlim,
            ylim=raw_ylim,
        )
        mappable = scatter_panel(
            axes[row, 1],
            sin_bucket["x"],
            sin_bucket["y"],
            sin_bucket["ls"],
            title=f"O3_fused vs {var}_sin",
            xlabel="O3_fused",
            ylabel=f"{var}_sin",
            xlim=phase_xlim,
            ylim=phase_ylim,
        )
        mappable = scatter_panel(
            axes[row, 2],
            cos_bucket["x"],
            cos_bucket["y"],
            cos_bucket["ls"],
            title=f"O3_fused vs {var}_cos",
            xlabel="O3_fused",
            ylabel=f"{var}_cos",
            xlim=phase_xlim,
            ylim=phase_ylim,
        )

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.035, pad=0.045)
    cbar.set_label("Ls (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot O3-environment scatter before and after PhaseWarp over the full Ls range."
    )
    parser.add_argument("--time-index", type=int, default=2, help="Input-window time index to analyze, 0-based.")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--points-per-sample", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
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
    raw_points, phase_points, total_samples, total_grid_points = collect_sampled_points(
        all_loader,
        frontend,
        time_index=args.time_index,
        points_per_sample=args.points_per_sample,
        seed=args.seed,
    )

    stem = f"all_ls_t{args.time_index:02d}_pps{args.points_per_sample}"
    raw_path = args.out_dir / f"o3_environment_scatter_raw_{stem}.png"
    phase_path = args.out_dir / f"o3_environment_scatter_phasewarp_{stem}.png"
    grouped_path = args.out_dir / f"o3_environment_scatter_raw_vs_phasewarp_{stem}.png"

    plot_raw(raw_path, raw_points, total_samples, args.points_per_sample)
    plot_phase(phase_path, phase_points, total_samples, args.points_per_sample)
    plot_grouped(grouped_path, raw_points, phase_points, total_samples, args.points_per_sample)

    sampled_points = total_samples * min(args.points_per_sample, lat_size * lon_size)
    print(f"Total sequence samples: {total_samples}")
    print(f"Total available sample-grid points: {total_grid_points}")
    print(f"Plotted sample-grid points per panel: {sampled_points}")
    print(f"Saved raw scatter: {raw_path}")
    print(f"Saved PhaseWarp scatter: {phase_path}")
    print(f"Saved grouped comparison: {grouped_path}")


if __name__ == "__main__":
    main()
