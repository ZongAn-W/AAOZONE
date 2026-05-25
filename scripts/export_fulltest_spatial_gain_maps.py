from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures"

DEFAULT_RAW_WEIGHT = ROOT / "models" / "训练结果" / "predrnnv2_raw_o3_uvst.pth"
DEFAULT_SPHERE_WEIGHT = ROOT / "models" / "训练结果" / "predrnnv2_phasewarp_o3_uvst.pth"
DEFAULT_STATS_NPZ = FIGURE_DIR / "predrnnv2_fulltest_spatial_gain_stats.npz"
DEFAULT_SUMMARY_JSON = FIGURE_DIR / "predrnnv2_fulltest_spatial_gain_summary.json"
DEFAULT_SUMMARY_FIG = FIGURE_DIR / "predrnnv2_fulltest_spatial_gain_summary.png"
DEFAULT_MEAN_GAIN_FIG = FIGURE_DIR / "predrnnv2_fulltest_mean_abs_error_reduction.png"
DEFAULT_REL_GAIN_FIG = FIGURE_DIR / "predrnnv2_fulltest_relative_error_reduction.png"
DEFAULT_WIN_FREQ_FIG = FIGURE_DIR / "predrnnv2_fulltest_sphere_win_frequency.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export full held-out test-set spatial gain maps for PredRNNv2 Raw vs SPHERE."
    )
    parser.add_argument("--compare-module", type=Path, default=None, help="Optional path to predrnnv2_phasewarp_compare.py.")
    parser.add_argument("--raw-weight", type=Path, default=DEFAULT_RAW_WEIGHT, help="Raw branch weight path.")
    parser.add_argument("--sphere-weight", type=Path, default=DEFAULT_SPHERE_WEIGHT, help="SPHERE branch weight path.")
    parser.add_argument("--window", type=int, default=3, help="Input window length.")
    parser.add_argument("--horizon", type=int, default=3, help="Prediction horizon.")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden dimension per PredRNNv2 layer.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of PredRNNv2 layers.")
    parser.add_argument("--filter-size", type=int, default=3, help="Conv filter size.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Evaluation device. Defaults to cuda when available.",
    )
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_NPZ, help="Compressed statistics output path.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON, help="Summary JSON output path.")
    parser.add_argument("--summary-fig", type=Path, default=DEFAULT_SUMMARY_FIG, help="Three-panel summary figure path.")
    parser.add_argument(
        "--mean-gain-fig",
        type=Path,
        default=DEFAULT_MEAN_GAIN_FIG,
        help="Single-panel mean absolute error reduction figure path.",
    )
    parser.add_argument(
        "--relative-gain-fig",
        type=Path,
        default=DEFAULT_REL_GAIN_FIG,
        help="Single-panel relative error reduction figure path.",
    )
    parser.add_argument(
        "--win-frequency-fig",
        type=Path,
        default=DEFAULT_WIN_FREQ_FIG,
        help="Single-panel SPHERE win-frequency figure path.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path)


def locate_compare_module() -> Path:
    candidates = sorted(
        path
        for path in ROOT.rglob("predrnnv2_phasewarp_compare.py")
        if path.parent.name == "训练模型" and (path.parent / "phase_warp_frontend.py").exists()
    )
    if not candidates:
        raise FileNotFoundError("Could not locate predrnnv2_phasewarp_compare.py in the project.")

    preferred_roots = ("特征消融实验", "基线", "模块消融实验")
    for root_name in preferred_roots:
        for candidate in candidates:
            if root_name in str(candidate):
                return candidate
    return candidates[0]


def load_compare_module(module_path: Path):
    module_dir = str(module_path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    spec = importlib.util.spec_from_file_location("aaozone_fulltest_spatial_gain_compare", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load compare module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_lat_lon() -> tuple[np.ndarray, np.ndarray]:
    nc_files = sorted((ROOT / "Dataset" / "OpenMars").glob("*.nc"))
    if not nc_files:
        raise FileNotFoundError("No OpenMars NetCDF files were found.")

    with nc.Dataset(nc_files[0]) as ds:
        lat = None
        lon = None
        for name in ("lat", "latitude", "LAT"):
            if name in ds.variables:
                lat = np.asarray(ds.variables[name][:], dtype=np.float32)
                break
        for name in ("lon", "longitude", "LON"):
            if name in ds.variables:
                lon = np.asarray(ds.variables[name][:], dtype=np.float32)
                break

    if lat is None or lon is None:
        raise KeyError("Could not read latitude/longitude from OpenMars data.")
    return lat, lon


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    if centers.ndim != 1 or centers.size < 2:
        raise ValueError("Expected a 1D coordinate array with at least two centers.")
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(centers.size + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


def orient_field(field: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if lat[0] <= lat[-1]:
        return field, lat
    return np.flip(field, axis=-2), lat[::-1]


def pick_device(mode: str) -> torch.device:
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(module, lat_size: int, lon_size: int, active_uvst: tuple[str, ...], use_phase_warp: bool, args):
    hidden_dims = [args.hidden_dim] * args.num_layers
    return module.PredRNNv2Forecaster(
        pred_len=args.horizon,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=active_uvst,
        use_phase_warp=use_phase_warp,
        hidden_dims=hidden_dims,
        filter_size=args.filter_size,
    )


def evaluate_fulltest_gain_maps(args: argparse.Namespace) -> dict[str, np.ndarray | float | int | str]:
    module_path = resolve_path(args.compare_module) if args.compare_module else locate_compare_module()
    module = load_compare_module(module_path)

    feature_cubes, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    active_uvst = ("U", "V", "S", "T")
    _, test_loader, y_mean, y_std, input_keys = module.build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=active_uvst,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
    )
    lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]

    raw_weight = resolve_path(args.raw_weight)
    sphere_weight = resolve_path(args.sphere_weight)
    if not raw_weight.exists():
        raise FileNotFoundError(f"Raw weight not found: {raw_weight}")
    if not sphere_weight.exists():
        raise FileNotFoundError(f"SPHERE weight not found: {sphere_weight}")

    device = pick_device(args.device)
    raw_model = build_model(module, lat_size, lon_size, active_uvst, use_phase_warp=False, args=args).to(device)
    sphere_model = build_model(module, lat_size, lon_size, active_uvst, use_phase_warp=True, args=args).to(device)
    raw_model.load_state_dict(torch.load(raw_weight, map_location=device))
    sphere_model.load_state_dict(torch.load(sphere_weight, map_location=device))
    raw_model.eval()
    sphere_model.eval()

    total_pairs = 0
    total_samples = 0
    scale = float(y_std) + 1e-6

    sum_reduction = np.zeros((lat_size, lon_size), dtype=np.float64)
    sum_raw_abs = np.zeros_like(sum_reduction)
    sum_sphere_abs = np.zeros_like(sum_reduction)
    win_count = np.zeros_like(sum_reduction)

    lead_sum_reduction = np.zeros((args.horizon, lat_size, lon_size), dtype=np.float64)
    lead_sum_raw_abs = np.zeros_like(lead_sum_reduction)
    lead_sum_sphere_abs = np.zeros_like(lead_sum_reduction)
    lead_win_count = np.zeros_like(lead_sum_reduction)

    with torch.no_grad():
        for batch_idx, (xb, lsb, yb) in enumerate(test_loader, start=1):
            xb = xb.to(device)
            lsb = lsb.to(device)

            raw_pred = raw_model(xb, lsb).cpu().numpy() * scale + float(y_mean)
            sphere_pred = sphere_model(xb, lsb).cpu().numpy() * scale + float(y_mean)
            truth = yb.numpy() * scale + float(y_mean)

            raw_abs = np.abs(raw_pred - truth).astype(np.float64)
            sphere_abs = np.abs(sphere_pred - truth).astype(np.float64)
            reduction = raw_abs - sphere_abs
            wins = (sphere_abs < raw_abs).astype(np.float64)

            sum_reduction += reduction.sum(axis=(0, 1))
            sum_raw_abs += raw_abs.sum(axis=(0, 1))
            sum_sphere_abs += sphere_abs.sum(axis=(0, 1))
            win_count += wins.sum(axis=(0, 1))

            lead_sum_reduction += reduction.sum(axis=0)
            lead_sum_raw_abs += raw_abs.sum(axis=0)
            lead_sum_sphere_abs += sphere_abs.sum(axis=0)
            lead_win_count += wins.sum(axis=0)

            batch_pairs = raw_abs.shape[0] * raw_abs.shape[1]
            total_pairs += batch_pairs
            total_samples += raw_abs.shape[0]

            if batch_idx % 10 == 0 or batch_idx == len(test_loader):
                print(
                    f"Processed {batch_idx}/{len(test_loader)} batches | "
                    f"test samples seen={total_samples}, sample-lead pairs={total_pairs}"
                )

    mean_abs_reduction = (sum_reduction / max(total_pairs, 1)).astype(np.float32)
    mean_raw_abs = (sum_raw_abs / max(total_pairs, 1)).astype(np.float32)
    mean_sphere_abs = (sum_sphere_abs / max(total_pairs, 1)).astype(np.float32)
    relative_reduction_pct = (100.0 * sum_reduction / np.maximum(sum_raw_abs, 1e-12)).astype(np.float32)
    win_frequency_pct = (100.0 * win_count / max(total_pairs, 1)).astype(np.float32)

    lead_mean_abs_reduction = (lead_sum_reduction / max(total_samples, 1)).astype(np.float32)
    lead_mean_raw_abs = (lead_sum_raw_abs / max(total_samples, 1)).astype(np.float32)
    lead_mean_sphere_abs = (lead_sum_sphere_abs / max(total_samples, 1)).astype(np.float32)
    lead_relative_reduction_pct = (100.0 * lead_sum_reduction / np.maximum(lead_sum_raw_abs, 1e-12)).astype(np.float32)
    lead_win_frequency_pct = (100.0 * lead_win_count / max(total_samples, 1)).astype(np.float32)

    global_raw_mae = float(sum_raw_abs.sum() / max(total_pairs * lat_size * lon_size, 1))
    global_sphere_mae = float(sum_sphere_abs.sum() / max(total_pairs * lat_size * lon_size, 1))
    global_mean_abs_reduction = float(sum_reduction.sum() / max(total_pairs * lat_size * lon_size, 1))
    global_relative_reduction_pct = float(100.0 * sum_reduction.sum() / max(sum_raw_abs.sum(), 1e-12))
    global_win_frequency_pct = float(
        100.0 * win_count.sum() / max(total_pairs * lat_size * lon_size, 1)
    )
    positive_gain_grid_fraction_pct = float(100.0 * np.mean(mean_abs_reduction > 0.0))
    majority_win_grid_fraction_pct = float(100.0 * np.mean(win_frequency_pct > 50.0))

    return {
        "compare_module_path": str(module_path),
        "raw_weight_path": str(raw_weight),
        "sphere_weight_path": str(sphere_weight),
        "input_keys": np.asarray(input_keys),
        "lat_size": lat_size,
        "lon_size": lon_size,
        "window": args.window,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "total_test_samples": total_samples,
        "total_sample_lead_pairs": total_pairs,
        "mean_abs_reduction": mean_abs_reduction,
        "relative_reduction_pct": relative_reduction_pct,
        "win_frequency_pct": win_frequency_pct,
        "mean_raw_abs": mean_raw_abs,
        "mean_sphere_abs": mean_sphere_abs,
        "lead_mean_abs_reduction": lead_mean_abs_reduction,
        "lead_relative_reduction_pct": lead_relative_reduction_pct,
        "lead_win_frequency_pct": lead_win_frequency_pct,
        "lead_mean_raw_abs": lead_mean_raw_abs,
        "lead_mean_sphere_abs": lead_mean_sphere_abs,
        "global_raw_mae": global_raw_mae,
        "global_sphere_mae": global_sphere_mae,
        "global_mean_abs_reduction": global_mean_abs_reduction,
        "global_relative_reduction_pct": global_relative_reduction_pct,
        "global_win_frequency_pct": global_win_frequency_pct,
        "positive_gain_grid_fraction_pct": positive_gain_grid_fraction_pct,
        "majority_win_grid_fraction_pct": majority_win_grid_fraction_pct,
    }


def save_stats(stats: dict[str, np.ndarray | float | int | str], lat: np.ndarray, lon: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(stats)
    payload["lat"] = lat.astype(np.float32)
    payload["lon"] = lon.astype(np.float32)
    np.savez_compressed(path, **payload)


def write_summary_json(stats: dict[str, np.ndarray | float | int | str], path: Path) -> None:
    per_lead = []
    lead_mean_abs_reduction = np.asarray(stats["lead_mean_abs_reduction"])
    lead_mean_raw_abs = np.asarray(stats["lead_mean_raw_abs"])
    lead_mean_sphere_abs = np.asarray(stats["lead_mean_sphere_abs"])
    lead_relative_reduction_pct = np.asarray(stats["lead_relative_reduction_pct"])
    lead_win_frequency_pct = np.asarray(stats["lead_win_frequency_pct"])
    for lead_idx in range(lead_mean_abs_reduction.shape[0]):
        per_lead.append(
            {
                "lead_index": int(lead_idx),
                "raw_mae": float(np.mean(lead_mean_raw_abs[lead_idx])),
                "sphere_mae": float(np.mean(lead_mean_sphere_abs[lead_idx])),
                "mean_abs_error_reduction": float(np.mean(lead_mean_abs_reduction[lead_idx])),
                "relative_error_reduction_pct": float(np.mean(lead_relative_reduction_pct[lead_idx])),
                "sphere_win_frequency_pct": float(np.mean(lead_win_frequency_pct[lead_idx])),
            }
        )

    summary = {
        "compare_module_path": str(stats["compare_module_path"]),
        "raw_weight_path": str(stats["raw_weight_path"]),
        "sphere_weight_path": str(stats["sphere_weight_path"]),
        "window": int(stats["window"]),
        "horizon": int(stats["horizon"]),
        "batch_size": int(stats["batch_size"]),
        "total_test_samples": int(stats["total_test_samples"]),
        "total_sample_lead_pairs": int(stats["total_sample_lead_pairs"]),
        "global_raw_mae": float(stats["global_raw_mae"]),
        "global_sphere_mae": float(stats["global_sphere_mae"]),
        "global_mean_abs_error_reduction": float(stats["global_mean_abs_reduction"]),
        "global_relative_error_reduction_pct": float(stats["global_relative_reduction_pct"]),
        "global_sphere_win_frequency_pct": float(stats["global_win_frequency_pct"]),
        "positive_gain_grid_fraction_pct": float(stats["positive_gain_grid_fraction_pct"]),
        "majority_win_grid_fraction_pct": float(stats["majority_win_grid_fraction_pct"]),
        "per_lead": per_lead,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def style_axes(ax) -> None:
    ax.set_xlabel("Longitude (deg)", fontsize=9)
    ax.set_ylabel("Latitude (deg)", fontsize=9)
    ax.tick_params(axis="both", labelsize=8.5, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def draw_map(
    ax,
    field: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    title: str,
    cbar_label: str,
    cmap: str,
    norm=None,
    vmin=None,
    vmax=None,
) -> None:
    mesh = ax.pcolormesh(lon_edges, lat_edges, field, shading="auto", cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11, pad=8)
    style_axes(ax)
    cbar = plt.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label, fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)


def compute_gain_norm(field: np.ndarray, floor: float) -> TwoSlopeNorm:
    limit = float(np.nanpercentile(np.abs(field), 98))
    limit = max(limit, floor)
    return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def plot_single_map(
    field: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    title: str,
    cbar_label: str,
    out_path: Path,
    cmap: str,
    norm=None,
    vmin=None,
    vmax=None,
) -> None:
    field_plot, lat_plot = orient_field(field, lat)
    lon_edges = centers_to_edges(lon)
    lat_edges = centers_to_edges(lat_plot)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
        }
    )

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    draw_map(ax, field_plot, lat_edges, lon_edges, title, cbar_label, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_summary_figure(stats: dict[str, np.ndarray | float | int | str], lat: np.ndarray, lon: np.ndarray, out_path: Path) -> None:
    mean_abs_reduction = np.asarray(stats["mean_abs_reduction"])
    relative_reduction_pct = np.asarray(stats["relative_reduction_pct"])
    win_frequency_pct = np.asarray(stats["win_frequency_pct"])

    mean_abs_reduction, lat_plot = orient_field(mean_abs_reduction, lat)
    relative_reduction_pct, _ = orient_field(relative_reduction_pct, lat)
    win_frequency_pct, _ = orient_field(win_frequency_pct, lat)

    lon_edges = centers_to_edges(lon)
    lat_edges = centers_to_edges(lat_plot)

    gain_norm = compute_gain_norm(mean_abs_reduction, floor=0.05)
    relative_norm = compute_gain_norm(relative_reduction_pct, floor=1.0)
    win_norm = TwoSlopeNorm(vmin=0.0, vcenter=50.0, vmax=100.0)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.3, 4.4))
    draw_map(
        axes[0],
        mean_abs_reduction,
        lat_edges,
        lon_edges,
        "Mean absolute error reduction",
        "Raw |e| - SPHERE |e|",
        cmap="RdBu_r",
        norm=gain_norm,
    )
    draw_map(
        axes[1],
        relative_reduction_pct,
        lat_edges,
        lon_edges,
        "Relative error reduction",
        "(Raw |e| - SPHERE |e|) / Raw |e|  (%)",
        cmap="RdBu_r",
        norm=relative_norm,
    )
    draw_map(
        axes[2],
        win_frequency_pct,
        lat_edges,
        lon_edges,
        "SPHERE better-than-Raw frequency",
        "Frequency (%)",
        cmap="RdBu_r",
        norm=win_norm,
    )

    fig.suptitle(
        "PredRNNv2 held-out test-set spatial gain maps",
        fontsize=13,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.01,
        (
            f"Samples={int(stats['total_test_samples'])}, "
            f"leads/sample={int(stats['horizon'])}, "
            f"global mean abs. reduction={float(stats['global_mean_abs_reduction']):.4f}, "
            f"global relative reduction={float(stats['global_relative_reduction_pct']):.2f}%, "
            f"global win frequency={float(stats['global_win_frequency_pct']):.2f}%"
        ),
        ha="center",
        fontsize=9,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    lat, lon = read_lat_lon()
    stats = evaluate_fulltest_gain_maps(args)

    stats_out = resolve_path(args.stats_out)
    summary_json = resolve_path(args.summary_json)
    summary_fig = resolve_path(args.summary_fig)
    mean_gain_fig = resolve_path(args.mean_gain_fig)
    relative_gain_fig = resolve_path(args.relative_gain_fig)
    win_frequency_fig = resolve_path(args.win_frequency_fig)

    save_stats(stats, lat, lon, stats_out)
    write_summary_json(stats, summary_json)
    plot_summary_figure(stats, lat, lon, summary_fig)

    mean_norm = compute_gain_norm(np.asarray(stats["mean_abs_reduction"]), floor=0.05)
    relative_norm = compute_gain_norm(np.asarray(stats["relative_reduction_pct"]), floor=1.0)
    win_norm = TwoSlopeNorm(vmin=0.0, vcenter=50.0, vmax=100.0)

    plot_single_map(
        np.asarray(stats["mean_abs_reduction"]),
        lat,
        lon,
        "Held-out mean absolute error reduction",
        "Raw |e| - SPHERE |e|",
        mean_gain_fig,
        cmap="RdBu_r",
        norm=mean_norm,
    )
    plot_single_map(
        np.asarray(stats["relative_reduction_pct"]),
        lat,
        lon,
        "Held-out relative error reduction",
        "(Raw |e| - SPHERE |e|) / Raw |e|  (%)",
        relative_gain_fig,
        cmap="RdBu_r",
        norm=relative_norm,
    )
    plot_single_map(
        np.asarray(stats["win_frequency_pct"]),
        lat,
        lon,
        "Held-out SPHERE better-than-Raw frequency",
        "Frequency (%)",
        win_frequency_fig,
        cmap="RdBu_r",
        norm=win_norm,
    )

    print("\n[Full Test-Set Spatial Gain Summary]")
    print(f"Compare module              : {stats['compare_module_path']}")
    print(f"Raw weight                  : {stats['raw_weight_path']}")
    print(f"SPHERE weight               : {stats['sphere_weight_path']}")
    print(f"Held-out test samples       : {int(stats['total_test_samples'])}")
    print(f"Sample-lead pairs / grid    : {int(stats['total_sample_lead_pairs'])}")
    print(f"Global Raw mean abs. error  : {float(stats['global_raw_mae']):.6f}")
    print(f"Global SPHERE mean abs. err.: {float(stats['global_sphere_mae']):.6f}")
    print(f"Global mean abs. reduction  : {float(stats['global_mean_abs_reduction']):.6f}")
    print(f"Global relative reduction   : {float(stats['global_relative_reduction_pct']):.2f}%")
    print(f"Global win frequency        : {float(stats['global_win_frequency_pct']):.2f}%")
    print(f"Positive-gain grid fraction : {float(stats['positive_gain_grid_fraction_pct']):.2f}%")
    print(f">50% win grid fraction      : {float(stats['majority_win_grid_fraction_pct']):.2f}%")
    print(f"Saved stats                 : {stats_out}")
    print(f"Saved summary JSON          : {summary_json}")
    print(f"Saved summary figure        : {summary_fig}")
    print(f"Saved mean gain figure      : {mean_gain_fig}")
    print(f"Saved relative gain figure  : {relative_gain_fig}")
    print(f"Saved win-frequency figure  : {win_frequency_fig}")


if __name__ == "__main__":
    main()
