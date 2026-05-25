from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO / "figures" / "phasewarp_geogrid_parameters"
DEFAULT_GRID_SOURCE = REPO / "Dataset" / "MERRA2" / "processed" / "merra2_earth_ozone_uvst_7d_pilot.npz"
DEFAULT_SOURCE_FILE = REPO / "figures" / "phasewarp_parameters" / "phasewarp_parameter_sources.txt"

CHANNELS = ("O3", "U", "V", "S", "T")
ENV_SUFFIX = {"U": "u", "V": "v", "S": "f", "T": "t"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize PhaseWarp parameters on latitude/longitude grids.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--grid-source", default=str(DEFAULT_GRID_SOURCE))
    parser.add_argument(
        "--weights",
        nargs="*",
        help="Optional label=path entries. If omitted, phasewarp_parameter_sources.txt is used.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--mode",
        choices=("summary", "branchwise", "both"),
        default="both",
        help="Which figure set to export.",
    )
    return parser.parse_args()


def load_weight_entries(entries: list[str] | None) -> dict[str, Path]:
    if entries:
        parsed: dict[str, Path] = {}
        for entry in entries:
            if "=" not in entry:
                raise ValueError(f"Expected label=path, got {entry!r}")
            label, raw_path = entry.split("=", 1)
            parsed[label] = Path(raw_path)
        return parsed

    if DEFAULT_SOURCE_FILE.exists():
        parsed = {}
        with DEFAULT_SOURCE_FILE.open("r", encoding="utf-8") as handle:
            for row in csv.reader(handle, delimiter="\t"):
                if len(row) != 2:
                    continue
                label, raw_path = row
                path = Path(raw_path)
                if path.exists():
                    parsed[label] = path
        if parsed:
            return parsed

    fallback = {}
    for path in sorted(REPO.rglob("predrnnv2_phasewarp_merra2*.pth")):
        stem = path.name.lower()
        if "global_o3_uvst" in stem:
            fallback["earth_global_uvst"] = path
        elif "global_o3_s" in stem:
            fallback["earth_region_global_s"] = path
        elif "global_o3_t" in stem:
            fallback["earth_region_global_t"] = path
        elif "equatorial_o3_uvst" in stem:
            fallback["earth_region_equatorial_uvst"] = path
        elif "equatorial_o3_s" in stem:
            fallback["earth_region_equatorial_s"] = path
        elif "equatorial_o3_t" in stem:
            fallback["earth_region_equatorial_t"] = path
        elif "nh_mid_o3_uvst" in stem:
            fallback["earth_region_nh_mid_uvst"] = path
        elif "nh_mid_o3_s" in stem:
            fallback["earth_region_nh_mid_s"] = path
        elif "nh_mid_o3_t" in stem:
            fallback["earth_region_nh_mid_t"] = path
        elif "sh_mid_o3_uvst" in stem:
            fallback["earth_region_sh_mid_uvst"] = path
        elif "sh_mid_o3_s" in stem:
            fallback["earth_region_sh_mid_s"] = path
        elif "sh_mid_o3_t" in stem:
            fallback["earth_region_sh_mid_t"] = path
    return fallback


def load_phasewarp_state(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    phase_state: dict[str, np.ndarray] = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("phase_warp.") and torch.is_tensor(value):
            phase_state[key] = value.detach().cpu().numpy().squeeze()
    if not phase_state:
        raise ValueError(f"No phase_warp.* tensors found in {path}")
    return phase_state


def load_grid_reference(path: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not path.exists():
        return None, None
    data = np.load(path, allow_pickle=False)
    lat = np.asarray(data["lat"], dtype=np.float32) if "lat" in data else None
    lon = np.asarray(data["lon"], dtype=np.float32) if "lon" in data else None
    return lat, lon


def infer_latitude(label: str, rows: int) -> np.ndarray:
    label = label.lower()
    if "equatorial" in label:
        return np.linspace(-30.0, 30.0, rows, dtype=np.float32)
    if "nh_mid" in label:
        return np.linspace(30.0, 60.0, rows, dtype=np.float32)
    if "sh_mid" in label:
        return np.linspace(-60.0, -30.0, rows, dtype=np.float32)
    return np.linspace(-90.0, 90.0, rows, dtype=np.float32)


def infer_longitude(cols: int, grid_lon: np.ndarray | None) -> np.ndarray:
    if grid_lon is not None and len(grid_lon) == cols:
        return np.asarray(grid_lon, dtype=np.float32)
    return np.linspace(-180.0, 180.0, cols, dtype=np.float32)


def resolve_coordinates(
    label: str,
    shape: tuple[int, int],
    grid_lat: np.ndarray | None,
    grid_lon: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = shape
    lat = grid_lat if grid_lat is not None and len(grid_lat) == rows else infer_latitude(label, rows)
    lon = infer_longitude(cols, grid_lon)
    return np.asarray(lat, dtype=np.float32), np.asarray(lon, dtype=np.float32)


def param(state: dict[str, np.ndarray], key: str) -> np.ndarray | None:
    if key not in state:
        return None
    return np.asarray(state[key], dtype=np.float32)


def branch_summary_maps(state: dict[str, np.ndarray], channel: str) -> dict[str, np.ndarray | None]:
    if channel == "O3":
        w = param(state, "phase_warp.w1_o3")
        b = param(state, "phase_warp.b1_o3")
        k = param(state, "phase_warp.k1_o3")
        if w is None or b is None or k is None:
            return {
                "Amplitude |W|": None,
                "Phase shift B": None,
                "Warp tanh(K)": None,
            }
        return {
            "Amplitude |W|": np.abs(w),
            "Phase shift B": b,
            "Warp tanh(K)": np.tanh(k),
        }

    suffix = ENV_SUFFIX[channel]
    w1 = param(state, f"phase_warp.w1_{suffix}")
    w2 = param(state, f"phase_warp.w2_{suffix}")
    b1 = param(state, f"phase_warp.b1_{suffix}")
    b2 = param(state, f"phase_warp.b2_{suffix}")
    k1_raw = param(state, f"phase_warp.k1_{suffix}")
    k2_raw = param(state, f"phase_warp.k2_{suffix}")
    if any(item is None for item in (w1, w2, b1, b2, k1_raw, k2_raw)):
        return {
            "Amplitude |W|": None,
            "Phase shift B": None,
            "Warp tanh(K)": None,
        }
    return {
        "Amplitude |W|": 0.5 * (np.abs(w1) + np.abs(w2)),
        "Phase shift B": 0.5 * (b1 + b2),
        "Warp tanh(K)": 0.5 * (np.tanh(k1_raw) + np.tanh(k2_raw)),
    }


def branchwise_maps(state: dict[str, np.ndarray], channel: str) -> dict[str, np.ndarray | None]:
    if channel == "O3":
        w = param(state, "phase_warp.w1_o3")
        b = param(state, "phase_warp.b1_o3")
        k = param(state, "phase_warp.k1_o3")
        if w is None or b is None or k is None:
            return {"W": None, "B": None, "K": None}
        return {
            "W": w,
            "B": b,
            "K": np.tanh(k),
        }

    suffix = ENV_SUFFIX[channel]
    w1 = param(state, f"phase_warp.w1_{suffix}")
    w2 = param(state, f"phase_warp.w2_{suffix}")
    b1 = param(state, f"phase_warp.b1_{suffix}")
    b2 = param(state, f"phase_warp.b2_{suffix}")
    k1 = param(state, f"phase_warp.k1_{suffix}")
    k2 = param(state, f"phase_warp.k2_{suffix}")
    return {
        "W_sin": w1,
        "W_cos": w2,
        "B_sin": b1,
        "B_cos": b2,
        "K_sin": np.tanh(k1) if k1 is not None else None,
        "K_cos": np.tanh(k2) if k2 is not None else None,
    }


def degree_label(value: float, axis: str) -> str:
    if abs(value) < 1e-6:
        return "0°"
    if axis == "lon":
        hemi = "E" if value > 0 else "W"
    else:
        hemi = "N" if value > 0 else "S"
    return f"{abs(value):.0f}°{hemi}"


def apply_geo_axes(ax: plt.Axes, lat: np.ndarray, lon: np.ndarray) -> None:
    ax.set_xlim(float(lon.min()), float(lon.max()))
    ax.set_ylim(float(lat.min()), float(lat.max()))
    ax.set_xticks(np.linspace(float(lon.min()), float(lon.max()), 5))
    ax.set_yticks(np.linspace(float(lat.min()), float(lat.max()), 5))
    ax.set_xticklabels([degree_label(v, "lon") for v in ax.get_xticks()])
    ax.set_yticklabels([degree_label(v, "lat") for v in ax.get_yticks()])
    ax.grid(color="white", alpha=0.22, linewidth=0.6)
    ax.tick_params(labelsize=8)


def finite_values(*arrays: np.ndarray) -> np.ndarray:
    values = np.concatenate([np.asarray(arr, dtype=np.float32).ravel() for arr in arrays])
    values = values[np.isfinite(values)]
    return values


def colormap_for(title: str) -> str:
    if "Amplitude" in title:
        return "magma"
    return "coolwarm"


def limits_for(arrays: list[np.ndarray], nonnegative: bool = False) -> tuple[float, float]:
    values = finite_values(*arrays)
    if values.size == 0:
        return (0.0, 1.0) if nonnegative else (-1.0, 1.0)
    if nonnegative:
        return 0.0, float(max(np.nanpercentile(values, 98), 1e-6))
    span = float(np.nanpercentile(np.abs(values), 98))
    span = max(span, 1e-6)
    return -span, span


def plot_geogrid_figure(
    *,
    label: str,
    title: str,
    channel_titles: list[str],
    rows: list[tuple[str, dict[str, np.ndarray]]],
    lat: np.ndarray,
    lon: np.ndarray,
    out_path: Path,
    dpi: int,
    row_label_width: float = 0.0,
) -> None:
    nrows = len(rows)
    ncols = len(channel_titles)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols + row_label_width, 3.0 * nrows), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.88, top=0.92, bottom=0.08, hspace=0.22, wspace=0.15)

    all_arrays_by_col: list[list[np.ndarray]] = [[] for _ in range(ncols)]
    for _, maps in rows:
        for col_idx, title in enumerate(channel_titles):
            arr = maps.get(title)
            if arr is not None:
                all_arrays_by_col[col_idx].append(arr)

    scales = []
    for title, arrays in zip(channel_titles, all_arrays_by_col):
        scales.append(limits_for(arrays, nonnegative="Amplitude" in title))

    last_im = None
    for row_idx, (row_name, maps) in enumerate(rows):
        for col_idx, col_title in enumerate(channel_titles):
            ax = axes[row_idx, col_idx]
            arr = maps.get(col_title)
            if row_idx == 0:
                ax.set_title(col_title, fontsize=10, weight="bold")
            if col_idx == 0:
                ax.set_ylabel(row_name, fontsize=10, weight="bold", rotation=0, labelpad=26, va="center")
            if arr is None:
                ax.set_facecolor("#f1f1f1")
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            vmin, vmax = scales[col_idx]
            im = ax.imshow(
                arr,
                origin="lower",
                extent=[float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())],
                cmap=colormap_for(col_title),
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
                interpolation="nearest",
            )
            apply_geo_axes(ax, lat, lon)
            last_im = im

    if last_im is not None:
        cax = fig.add_axes([0.905, 0.18, 0.016, 0.60])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label("Parameter value", fontsize=9)

    fig.suptitle(title, fontsize=14, weight="bold")
    fig.text(
        0.5,
        0.01,
        "Each panel is plotted on a latitude/longitude grid. Summary view collapses the sin/cos branches into amplitude, phase shift, and warp strength.",
        ha="center",
        fontsize=8.5,
    )
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def make_summary_rows(label: str, state: dict[str, np.ndarray]) -> list[tuple[str, dict[str, np.ndarray]]]:
    rows = []
    for channel in CHANNELS:
        maps = branch_summary_maps(state, channel)
        rows.append((channel, maps))
    return rows


def make_branchwise_rows(label: str, state: dict[str, np.ndarray]) -> list[tuple[str, dict[str, np.ndarray]]]:
    rows = []
    for channel in CHANNELS:
        maps = branchwise_maps(state, channel)
        if channel == "O3":
            maps = {
                "W_sin": maps["W"],
                "W_cos": None,
                "B_sin": maps["B"],
                "B_cos": None,
                "K_sin": maps["K"],
                "K_cos": None,
            }
        rows.append((channel, maps))
    return rows


def write_summary_table(records: list[dict[str, object]], out_path: Path) -> None:
    if not records:
        return
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_lat, grid_lon = load_grid_reference(Path(args.grid_source))
    weights = load_weight_entries(args.weights)
    if not weights:
        raise RuntimeError("No weight files found.")

    summary_stats: list[dict[str, object]] = []
    for label, path in weights.items():
        state = load_phasewarp_state(path)
        first_key = "phase_warp.w1_o3"
        shape = tuple(np.asarray(state[first_key]).shape)
        lat, lon = resolve_coordinates(label, shape, grid_lat, grid_lon)

        if args.mode in {"summary", "both"}:
            summary_rows = make_summary_rows(label, state)
            summary_path = out_dir / f"{label}_summary_geogrid.png"
            plot_geogrid_figure(
                label=label,
                title=f"PhaseWarp summary geogrid: {label}",
                channel_titles=["Amplitude |W|", "Phase shift B", "Warp tanh(K)"],
                rows=summary_rows,
                lat=lat,
                lon=lon,
                out_path=summary_path,
                dpi=args.dpi,
            )

        if args.mode in {"branchwise", "both"}:
            branch_rows = make_branchwise_rows(label, state)
            branch_path = out_dir / f"{label}_branchwise_geogrid.png"
            plot_geogrid_figure(
                label=label,
                title=f"PhaseWarp branchwise geogrid: {label}",
                channel_titles=["W_sin", "W_cos", "B_sin", "B_cos", "K_sin", "K_cos"],
                rows=branch_rows,
                lat=lat,
                lon=lon,
                out_path=branch_path,
                dpi=args.dpi,
            )

        summary_stats.append(
            {
                "label": label,
                "path": str(path),
                "shape": "x".join(str(x) for x in shape),
                "lat_min": float(lat.min()),
                "lat_max": float(lat.max()),
                "lon_min": float(lon.min()),
                "lon_max": float(lon.max()),
            }
        )

    write_summary_table(summary_stats, out_dir / "phasewarp_geogrid_sources.csv")
    print(f"Saved geogrid visualizations to: {out_dir}")


if __name__ == "__main__":
    main()
