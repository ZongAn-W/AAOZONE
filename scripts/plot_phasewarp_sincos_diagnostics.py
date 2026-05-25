import argparse
import csv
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
COLORS = {
    "raw": "#555555",
    "sin": "#2166ac",
    "cos": "#b2182b",
    "U": "#1f77b4",
    "V": "#ff7f0e",
    "S": "#2ca02c",
    "T": "#9467bd",
}


def collect_sample_metrics(test_loader, frontend, time_index):
    rows = []
    sample_offset = 0
    with torch.no_grad():
        for xb, lsb, _ in test_loader:
            phase = frontend(xb, lsb)
            raw = xb[:, time_index].cpu().numpy()
            mod = phase[:, time_index].cpu().numpy()
            ls_values = (lsb[:, time_index] % 360.0).cpu().numpy()
            batch_size = raw.shape[0]

            for local_idx in range(batch_size):
                sample_index = sample_offset + local_idx
                for var in VARS:
                    raw_map = raw[local_idx, RAW_LABELS.index(var)]
                    sin_map = mod[local_idx, PHASE_LABELS.index(f"{var}_sin")]
                    cos_map = mod[local_idx, PHASE_LABELS.index(f"{var}_cos")]

                    raw_power = float(np.mean(np.square(raw_map)))
                    sin_power = float(np.mean(np.square(sin_map)))
                    cos_power = float(np.mean(np.square(cos_map)))
                    denom = sin_power + cos_power + 1e-12
                    rows.append(
                        {
                            "sample_index": sample_index,
                            "time_index": time_index,
                            "variable": var,
                            "ls_deg": float(ls_values[local_idx]),
                            "raw_mean": float(np.mean(raw_map)),
                            "sin_mean": float(np.mean(sin_map)),
                            "cos_mean": float(np.mean(cos_map)),
                            "raw_rms": raw_power ** 0.5,
                            "sin_rms": sin_power ** 0.5,
                            "cos_rms": cos_power ** 0.5,
                            "raw_power": raw_power,
                            "sin_power": sin_power,
                            "cos_power": cos_power,
                            "sin_power_share": sin_power / denom,
                            "cos_power_share": cos_power / denom,
                        }
                    )
            sample_offset += batch_size
    return rows


def bin_metrics(rows, bin_width):
    edges = np.arange(0.0, 360.0 + bin_width, bin_width, dtype=float)
    if edges[-1] < 360.0:
        edges = np.append(edges, 360.0)
    binned = []
    for var in VARS:
        var_rows = [row for row in rows if row["variable"] == var]
        ls = np.asarray([row["ls_deg"] for row in var_rows])
        bin_ids = np.digitize(ls, edges, right=False) - 1
        bin_ids = np.clip(bin_ids, 0, len(edges) - 2)
        for bin_idx in range(len(edges) - 1):
            selected = [row for row, row_bin in zip(var_rows, bin_ids) if row_bin == bin_idx]
            record = {
                "variable": var,
                "bin_start": float(edges[bin_idx]),
                "bin_end": float(edges[bin_idx + 1]),
                "bin_center": float((edges[bin_idx] + edges[bin_idx + 1]) / 2.0),
                "count": len(selected),
            }
            for key in (
                "raw_mean",
                "sin_mean",
                "cos_mean",
                "raw_rms",
                "sin_rms",
                "cos_rms",
                "raw_power",
                "sin_power",
                "cos_power",
                "sin_power_share",
                "cos_power_share",
            ):
                record[key] = float(np.mean([row[key] for row in selected])) if selected else np.nan
            binned.append(record)
    return binned


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def valid_xy(records, x_key, *y_keys):
    x = np.asarray([record[x_key] for record in records], dtype=float)
    ys = [np.asarray([record[key] for record in records], dtype=float) for key in y_keys]
    mask = np.isfinite(x)
    for y in ys:
        mask &= np.isfinite(y)
    return (x[mask], *[y[mask] for y in ys])


def plot_binned_energy(path, binned_rows, time_index, bin_width):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=220, sharex=True)
    axes = axes.ravel()
    fig.suptitle(f"PhaseWarp Sin/Cos RMS Energy by Ls | window t={time_index}, bin={bin_width:g} deg")

    for ax, var in zip(axes, VARS):
        records = [row for row in binned_rows if row["variable"] == var and row["count"] > 0]
        x, raw, sin, cos = valid_xy(records, "bin_center", "raw_rms", "sin_rms", "cos_rms")
        ax.plot(x, raw, color=COLORS["raw"], linewidth=1.2, marker="o", markersize=3, label="Raw RMS")
        ax.plot(x, sin, color=COLORS["sin"], linewidth=1.5, marker="o", markersize=3, label="Sin RMS")
        ax.plot(x, cos, color=COLORS["cos"], linewidth=1.5, marker="o", markersize=3, label="Cos RMS")
        ax.set_title(var)
        ax.set_xlim(0, 360)
        ax.set_xticks(np.arange(0, 361, 60))
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.set_ylabel("Spatial RMS")
        if ax in axes[2:]:
            ax.set_xlabel("Ls bin center (deg)")
    axes[0].legend(frameon=False, fontsize=8, ncol=3)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_sincos_scatter(path, rows, time_index):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.4), dpi=220)
    axes = axes.ravel()
    fig.suptitle(f"Sample-Level Sin vs Cos RMS Energy | colored by Ls, window t={time_index}")

    mappable = None
    for ax, var in zip(axes, VARS):
        records = [row for row in rows if row["variable"] == var]
        x = np.asarray([row["sin_rms"] for row in records], dtype=float)
        y = np.asarray([row["cos_rms"] for row in records], dtype=float)
        c = np.asarray([row["ls_deg"] for row in records], dtype=float)
        mappable = ax.scatter(
            x,
            y,
            c=c,
            s=8,
            alpha=0.7,
            cmap="twilight_shifted",
            vmin=0,
            vmax=360,
            linewidths=0,
        )
        lim = max(float(np.nanmax(x)), float(np.nanmax(y)), 1e-6)
        ax.plot([0, lim], [0, lim], color="#777777", linewidth=0.8, linestyle="--")
        ax.set_xlim(0, lim * 1.04)
        ax.set_ylim(0, lim * 1.04)
        ax.set_title(var)
        ax.set_xlabel("Sin branch RMS")
        ax.set_ylabel("Cos branch RMS")
        ax.grid(True, alpha=0.22, linewidth=0.6)

    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.045, pad=0.08)
    cbar.set_label("Ls (deg)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_energy_share(path, binned_rows, time_index, bin_width):
    fig, ax = plt.subplots(figsize=(10.8, 5.2), dpi=220)
    fig.suptitle(f"Sin-Branch Power Share by Ls | window t={time_index}, bin={bin_width:g} deg")
    for var in VARS:
        records = [row for row in binned_rows if row["variable"] == var and row["count"] > 0]
        x, share = valid_xy(records, "bin_center", "sin_power_share")
        ax.plot(
            x,
            share,
            linewidth=1.7,
            marker="o",
            markersize=3,
            color=COLORS[var],
            label=var,
        )
    ax.axhline(0.5, color="#555555", linewidth=0.9, linestyle="--")
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, 361, 60))
    ax.set_xlabel("Ls bin center (deg)")
    ax.set_ylabel("Sin power / (sin power + cos power)")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, ncol=4)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot PhaseWarp sin/cos branch diagnostics over the held-out set.")
    parser.add_argument("--time-index", type=int, default=2, help="Input-window time index to analyze, 0-based.")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bin-width", type=float, default=10.0)
    parser.add_argument(
        "--split",
        choices=("test", "all"),
        default="test",
        help="Use held-out/test sequences or all sequences from the full time series.",
    )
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
    if args.split == "all":
        from torch.utils.data import ConcatDataset, DataLoader

        target_loader = DataLoader(
            ConcatDataset([train_loader.dataset, test_loader.dataset]),
            batch_size=args.batch_size,
            shuffle=False,
        )
    else:
        target_loader = test_loader

    frontend = load_frontend_from_checkpoint(lat_size, lon_size, args.checkpoint)
    rows = collect_sample_metrics(target_loader, frontend, args.time_index)
    binned_rows = bin_metrics(rows, args.bin_width)

    stem = f"{args.split}_t{args.time_index:02d}_bin{args.bin_width:g}".replace(".", "p")
    sample_csv = args.out_dir / f"phasewarp_sincos_sample_metrics_{stem}.csv"
    binned_csv = args.out_dir / f"phasewarp_sincos_binned_metrics_{stem}.csv"
    energy_path = args.out_dir / f"phasewarp_sincos_binned_energy_by_ls_{stem}.png"
    scatter_path = args.out_dir / f"phasewarp_sincos_scatter_by_ls_{stem}.png"
    share_path = args.out_dir / f"phasewarp_sincos_energy_share_by_ls_{stem}.png"

    write_csv(sample_csv, rows, list(rows[0]))
    write_csv(binned_csv, binned_rows, list(binned_rows[0]))
    plot_binned_energy(energy_path, binned_rows, args.time_index, args.bin_width)
    plot_sincos_scatter(scatter_path, rows, args.time_index)
    plot_energy_share(share_path, binned_rows, args.time_index, args.bin_width)

    print(f"Saved binned energy figure: {energy_path}")
    print(f"Saved sin-cos scatter figure: {scatter_path}")
    print(f"Saved energy share figure: {share_path}")
    print(f"Saved sample metrics: {sample_csv}")
    print(f"Saved binned metrics: {binned_csv}")


if __name__ == "__main__":
    main()
