import argparse
import csv
import os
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
    VARIANT_SPECS,
    build_frontend,
    build_grid_dataloaders,
    load_aligned_cube,
    normalize_active_uvst,
)


RAW_LABELS = ("O3", "U", "V", "S", "T")
PHASE_LABELS = (
    "O3_fused",
    "U_sin",
    "U_cos",
    "V_sin",
    "V_cos",
    "S_sin",
    "S_cos",
    "T_sin",
    "T_cos",
)
GROUPS = (
    ("O3", ("O3", "O3_fused")),
    ("U", ("U", "U_sin", "U_cos")),
    ("V", ("V", "V_sin", "V_cos")),
    ("S", ("S", "S_sin", "S_cos")),
    ("T", ("T", "T_sin", "T_cos")),
)


def robust_symmetric_limits(arrays, q=98.0, min_span=1e-6):
    values = np.concatenate([np.asarray(a, dtype=np.float32).reshape(-1) for a in arrays])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0
    span = float(np.nanpercentile(np.abs(values), q))
    span = max(span, min_span)
    return -span, span


def add_map(ax, data, title, vmin, vmax, cmap="RdBu_r"):
    im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def write_stats(path, raw_maps, phase_maps, ls_value, sample_index, time_index):
    rows = []
    for family, labels, maps in (
        ("raw", RAW_LABELS, raw_maps),
        ("phasewarp", PHASE_LABELS, phase_maps),
    ):
        for idx, label in enumerate(labels):
            values = np.asarray(maps[idx], dtype=np.float64)
            rows.append(
                {
                    "family": family,
                    "channel": label,
                    "sample_index": sample_index,
                    "time_index": time_index,
                    "ls_deg": f"{ls_value:.6f}",
                    "mean": f"{np.nanmean(values):.8f}",
                    "std": f"{np.nanstd(values):.8f}",
                    "min": f"{np.nanmin(values):.8f}",
                    "p02": f"{np.nanpercentile(values, 2):.8f}",
                    "p98": f"{np.nanpercentile(values, 98):.8f}",
                    "max": f"{np.nanmax(values):.8f}",
                }
            )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_all_sample_maps(test_loader, frontend, time_index):
    raw_batches = []
    phase_batches = []
    ls_batches = []

    with torch.no_grad():
        for xb, lsb, _ in test_loader:
            phase = frontend(xb, lsb)
            raw_batches.append(xb[:, time_index].cpu().numpy())
            phase_batches.append(phase[:, time_index].cpu().numpy())
            ls_batches.append((lsb[:, time_index] % 360.0).cpu().numpy())

    return (
        np.concatenate(raw_batches, axis=0),
        np.concatenate(phase_batches, axis=0),
        np.concatenate(ls_batches, axis=0),
    )


def plot_all_samples_zonal(path, raw_all, phase_all, ls_all, time_index):
    raw_zonal = raw_all.mean(axis=-1)  # [N, C, lat]
    phase_zonal = phase_all.mean(axis=-1)
    raw_vmin, raw_vmax = robust_symmetric_limits([raw_zonal[:, idx, :] for idx in range(raw_zonal.shape[1])])
    phase_vmin, phase_vmax = robust_symmetric_limits([phase_zonal[:, idx, :] for idx in range(phase_zonal.shape[1])])

    fig = plt.figure(figsize=(18.0, 8.8), dpi=220)
    gs = fig.add_gridspec(
        4,
        9,
        height_ratios=[0.10, 1.0, 0.10, 1.0],
        hspace=0.42,
        wspace=0.08,
    )
    fig.suptitle(
        f"All Held-Out Samples Before Backbone | zonal profiles, window t={time_index}, N={len(ls_all)}",
        fontsize=13,
        y=0.98,
    )

    raw_axes = []
    for idx, label in enumerate(RAW_LABELS):
        ax = fig.add_subplot(gs[1, idx])
        data = raw_zonal[:, idx, :].T
        im_raw = ax.imshow(data, origin="lower", aspect="auto", cmap="RdBu_r", vmin=raw_vmin, vmax=raw_vmax)
        ax.set_title(f"Raw {label}", fontsize=9)
        ax.set_xticks([])
        if idx == 0:
            ax.set_ylabel("Latitude grid")
        else:
            ax.set_yticks([])
        raw_axes.append(ax)
    for idx in range(len(RAW_LABELS), 9):
        ax = fig.add_subplot(gs[1, idx])
        ax.axis("off")

    phase_axes = []
    for idx, label in enumerate(PHASE_LABELS):
        ax = fig.add_subplot(gs[3, idx])
        data = phase_zonal[:, idx, :].T
        im_phase = ax.imshow(data, origin="lower", aspect="auto", cmap="RdBu_r", vmin=phase_vmin, vmax=phase_vmax)
        ax.set_title(label, fontsize=9)
        if idx in (0, 4, 8):
            ax.set_xlabel("Test sample")
        else:
            ax.set_xticklabels([])
        if idx == 0:
            ax.set_ylabel("Latitude grid")
        else:
            ax.set_yticks([])
        phase_axes.append(ax)

    cbar_raw_ax = fig.add_subplot(gs[2, 1:4])
    cbar_raw = fig.colorbar(im_raw, cax=cbar_raw_ax, orientation="horizontal")
    cbar_raw.set_label("Raw branch standardized value", fontsize=9)
    cbar_phase_ax = fig.add_subplot(gs[2, 5:8])
    cbar_phase = fig.colorbar(im_phase, cax=cbar_phase_ax, orientation="horizontal")
    cbar_phase.set_label("PhaseWarp branch standardized/modulated value", fontsize=9)

    ls_ax = fig.add_subplot(gs[0, :])
    ls_ax.plot(np.arange(len(ls_all)), ls_all, color="#444444", linewidth=0.7)
    ls_ax.set_xlim(0, max(1, len(ls_all) - 1))
    ls_ax.set_ylabel("Ls", fontsize=7)
    ls_ax.set_xticks([])
    ls_ax.tick_params(axis="y", labelsize=7)
    ls_ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_all_samples_flatgrid(path, raw_all, phase_all, time_index):
    raw_vmin, raw_vmax = robust_symmetric_limits([raw_all[:, idx, :, :] for idx in range(raw_all.shape[1])])
    phase_vmin, phase_vmax = robust_symmetric_limits([phase_all[:, idx, :, :] for idx in range(phase_all.shape[1])])

    fig = plt.figure(figsize=(18.0, 8.8), dpi=220)
    gs = fig.add_gridspec(
        3,
        9,
        height_ratios=[1.0, 0.10, 1.0],
        hspace=0.42,
        wspace=0.08,
    )
    fig.suptitle(
        f"All Held-Out Samples Before Backbone | flattened lat-lon grid, window t={time_index}",
        fontsize=13,
        y=0.98,
    )

    raw_axes = []
    for idx, label in enumerate(RAW_LABELS):
        ax = fig.add_subplot(gs[0, idx])
        data = raw_all[:, idx, :, :].reshape(raw_all.shape[0], -1).T
        im_raw = ax.imshow(data, origin="lower", aspect="auto", cmap="RdBu_r", vmin=raw_vmin, vmax=raw_vmax)
        ax.set_title(f"Raw {label}", fontsize=9)
        ax.set_xticks([])
        if idx == 0:
            ax.set_ylabel("Flattened grid cell")
        else:
            ax.set_yticks([])
        raw_axes.append(ax)
    for idx in range(len(RAW_LABELS), 9):
        ax = fig.add_subplot(gs[0, idx])
        ax.axis("off")

    phase_axes = []
    for idx, label in enumerate(PHASE_LABELS):
        ax = fig.add_subplot(gs[2, idx])
        data = phase_all[:, idx, :, :].reshape(phase_all.shape[0], -1).T
        im_phase = ax.imshow(data, origin="lower", aspect="auto", cmap="RdBu_r", vmin=phase_vmin, vmax=phase_vmax)
        ax.set_title(label, fontsize=9)
        if idx in (0, 4, 8):
            ax.set_xlabel("Test sample")
        else:
            ax.set_xticklabels([])
        if idx == 0:
            ax.set_ylabel("Flattened grid cell")
        else:
            ax.set_yticks([])
        phase_axes.append(ax)

    cbar_raw_ax = fig.add_subplot(gs[1, 1:4])
    cbar_raw = fig.colorbar(im_raw, cax=cbar_raw_ax, orientation="horizontal")
    cbar_raw.set_label("Raw branch standardized value", fontsize=9)
    cbar_phase_ax = fig.add_subplot(gs[1, 5:8])
    cbar_phase = fig.colorbar(im_phase, cax=cbar_phase_ax, orientation="horizontal")
    cbar_phase.set_label("PhaseWarp branch standardized/modulated value", fontsize=9)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_overview(path, raw_maps, phase_maps, ls_value, sample_index, time_index):
    fig = plt.figure(figsize=(15.5, 7.0), dpi=220)
    gs = fig.add_gridspec(2, 9, height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.08)
    fig.suptitle(
        f"Input Channels Before Backbone | sample={sample_index}, window t={time_index}, Ls={ls_value:.2f} deg",
        fontsize=13,
        y=0.98,
    )

    raw_vmin, raw_vmax = robust_symmetric_limits(raw_maps)
    phase_vmin, phase_vmax = robust_symmetric_limits(phase_maps)

    raw_axes = []
    for idx, label in enumerate(RAW_LABELS):
        ax = fig.add_subplot(gs[0, idx])
        im_raw = add_map(ax, raw_maps[idx], f"Raw {label}", raw_vmin, raw_vmax)
        raw_axes.append(ax)
    for idx in range(len(RAW_LABELS), 9):
        ax = fig.add_subplot(gs[0, idx])
        ax.axis("off")

    phase_axes = []
    for idx, label in enumerate(PHASE_LABELS):
        ax = fig.add_subplot(gs[1, idx])
        im_phase = add_map(ax, phase_maps[idx], label, phase_vmin, phase_vmax)
        phase_axes.append(ax)

    cbar_raw = fig.colorbar(im_raw, ax=raw_axes, orientation="horizontal", fraction=0.05, pad=0.08)
    cbar_raw.set_label("Raw branch standardized value", fontsize=9)
    cbar_phase = fig.colorbar(im_phase, ax=phase_axes, orientation="horizontal", fraction=0.05, pad=0.08)
    cbar_phase.set_label("PhaseWarp branch standardized/modulated value", fontsize=9)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_grouped(path, raw_dict, phase_dict, ls_value, sample_index, time_index):
    fig, axes = plt.subplots(len(GROUPS), 3, figsize=(10.5, 13.2), dpi=220, constrained_layout=True)
    fig.suptitle(
        f"Raw vs PhaseWarp Channel Groups | sample={sample_index}, window t={time_index}, Ls={ls_value:.2f} deg",
        fontsize=13,
    )

    for row, (group_name, labels) in enumerate(GROUPS):
        maps = []
        for label in labels:
            maps.append(raw_dict[label] if label in raw_dict else phase_dict[label])
        vmin, vmax = robust_symmetric_limits(maps)

        for col in range(3):
            ax = axes[row, col]
            if col >= len(labels):
                ax.axis("off")
                continue
            label = labels[col]
            data = raw_dict[label] if label in raw_dict else phase_dict[label]
            prefix = "Raw" if label in raw_dict else "PhaseWarp"
            im = add_map(ax, data, f"{prefix} {label}", vmin, vmax)
            if col == 0:
                ax.set_ylabel(group_name, fontsize=11, rotation=0, labelpad=22, va="center")
        cbar = fig.colorbar(im, ax=axes[row, :], orientation="vertical", fraction=0.018, pad=0.01)
        cbar.ax.tick_params(labelsize=7)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def load_frontend_from_checkpoint(lat_size, lon_size, checkpoint_path):
    active_uvst = normalize_active_uvst(ACTIVE_UVST_SUBSET)
    frontend = build_frontend(
        variant_spec=VARIANT_SPECS["phasewarp_full"],
        raw_input_dim=1 + len(active_uvst),
        active_uvst=active_uvst,
        spatial_shape=(lat_size, lon_size),
    )

    state = torch.load(checkpoint_path, map_location="cpu")
    frontend_state = {
        key.replace("frontend.", "", 1): value
        for key, value in state.items()
        if key.startswith("frontend.")
    }
    missing, unexpected = frontend.load_state_dict(frontend_state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys. missing={missing}, unexpected={unexpected}")
    frontend.eval()
    return frontend


def main():
    parser = argparse.ArgumentParser(
        description="Visualize raw input channels and PhaseWarp-front-end channels before the forecasting backbone."
    )
    parser.add_argument("--sample-index", type=int, default=0, help="Index inside the held-out/test sequence set.")
    parser.add_argument("--time-index", type=int, default=2, help="Input-window time index to visualize, 0-based.")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="Also export figures that include every held-out sample at the selected input-window time index.",
    )
    parser.add_argument(
        "--save-all-npz",
        action="store_true",
        help="Save raw/PhaseWarp arrays for all held-out samples. This can be large.",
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
    _, test_loader, _, _, input_keys = build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=ACTIVE_UVST_SUBSET,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
    )

    test_dataset = test_loader.dataset
    if not (0 <= args.sample_index < len(test_dataset)):
        raise IndexError(f"sample-index must be in [0, {len(test_dataset) - 1}], got {args.sample_index}")
    if not (0 <= args.time_index < args.window):
        raise IndexError(f"time-index must be in [0, {args.window - 1}], got {args.time_index}")

    xb, lsb, _ = test_dataset[args.sample_index]
    x_batch = xb.unsqueeze(0)
    ls_batch = lsb.unsqueeze(0)

    frontend = load_frontend_from_checkpoint(lat_size, lon_size, args.checkpoint)
    with torch.no_grad():
        phase = frontend(x_batch, ls_batch).squeeze(0).cpu().numpy()
    raw = xb.cpu().numpy()
    ls_value = float(lsb[args.time_index].item() % 360.0)

    raw_maps = raw[args.time_index]
    phase_maps = phase[args.time_index]
    raw_dict = {label: raw_maps[idx] for idx, label in enumerate(RAW_LABELS)}
    phase_dict = {label: phase_maps[idx] for idx, label in enumerate(PHASE_LABELS)}

    stem = f"sample{args.sample_index:04d}_t{args.time_index:02d}_ls{ls_value:06.2f}".replace(".", "p")
    overview_path = args.out_dir / f"phasewarp_input_channels_overview_{stem}.png"
    grouped_path = args.out_dir / f"phasewarp_input_channels_grouped_{stem}.png"
    stats_path = args.out_dir / f"phasewarp_input_channels_stats_{stem}.csv"

    plot_overview(overview_path, raw_maps, phase_maps, ls_value, args.sample_index, args.time_index)
    plot_grouped(grouped_path, raw_dict, phase_dict, ls_value, args.sample_index, args.time_index)
    write_stats(stats_path, raw_maps, phase_maps, ls_value, args.sample_index, args.time_index)

    print(f"Input keys: {input_keys}")
    print(f"Raw tensor shape [T,C,H,W]: {tuple(raw.shape)}")
    print(f"PhaseWarp tensor shape [T,C,H,W]: {tuple(phase.shape)}")
    print(f"Saved overview: {overview_path}")
    print(f"Saved grouped: {grouped_path}")
    print(f"Saved stats: {stats_path}")

    if args.all_samples:
        all_raw, all_phase, all_ls = collect_all_sample_maps(test_loader, frontend, args.time_index)
        all_stem = f"all_test_t{args.time_index:02d}_n{all_raw.shape[0]}"
        zonal_path = args.out_dir / f"phasewarp_input_channels_all_samples_zonal_{all_stem}.png"
        flatgrid_path = args.out_dir / f"phasewarp_input_channels_all_samples_flatgrid_{all_stem}.png"

        plot_all_samples_zonal(zonal_path, all_raw, all_phase, all_ls, args.time_index)
        plot_all_samples_flatgrid(flatgrid_path, all_raw, all_phase, args.time_index)
        print(f"All-sample raw tensor shape [N,C,H,W]: {tuple(all_raw.shape)}")
        print(f"All-sample PhaseWarp tensor shape [N,C,H,W]: {tuple(all_phase.shape)}")
        print(f"Saved all-sample zonal figure: {zonal_path}")
        print(f"Saved all-sample flat-grid figure: {flatgrid_path}")

        if args.save_all_npz:
            npz_path = args.out_dir / f"phasewarp_input_channels_all_samples_{all_stem}.npz"
            np.savez_compressed(
                npz_path,
                raw=all_raw.astype(np.float32),
                phasewarp=all_phase.astype(np.float32),
                ls=all_ls.astype(np.float32),
                raw_labels=np.asarray(RAW_LABELS),
                phase_labels=np.asarray(PHASE_LABELS),
            )
            print(f"Saved all-sample arrays: {npz_path}")


if __name__ == "__main__":
    main()
