"""
Visualize phase-conditioned environmental-variable hysteresis.

This script focuses on the mechanism behind PhaseWarp:
seasonal phase changes environmental variables, and ozone response to the same
environmental-variable value can differ between seasonal branches.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import netCDF4 as nc
import numpy as np


MARS_COLOR = "#b24a3a"
EARTH_COLOR = "#246b8f"
GRID_COLOR = "#d7dde2"
VAR_COLORS = {
    "O3": "#1f2933",
    "T": "#d55e00",
    "S": "#e69f00",
    "U": "#0072b2",
    "V": "#009e73",
}
REGIONS = {
    "Global": (-90.0, 90.0),
    "Equatorial": (-20.0, 20.0),
    "NH mid-lat": (30.0, 60.0),
    "SH mid-lat": (-60.0, -30.0),
}
ENV_NAMES = {
    "T": "Temperature",
    "S": "Solar flux",
    "U": "Zonal wind",
    "V": "Meridional wind",
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Make phase-environment hysteresis figures.")
    parser.add_argument("--repo-root", default=str(repo_root))
    parser.add_argument(
        "--earth-prepared",
        default=str(
            repo_root
            / "Dataset"
            / "MERRA2"
            / "processed"
            / "merra2_models_train_daily_8to2_train_full2020.npz"
        ),
    )
    parser.add_argument("--output-dir", default=str(repo_root / "figures" / "phase_hysteresis"))
    parser.add_argument("--bins", type=int, default=72)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


def area_weighted_mean(field: np.ndarray, lat: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float64)
    mask = (lat >= bounds[0]) & (lat <= bounds[1])
    if not np.any(mask):
        raise ValueError(f"No latitude cells in bounds {bounds}")
    weights = np.cos(np.deg2rad(lat[mask])).astype(np.float64)[:, None]
    weights = np.clip(weights, 0.0, None)
    sub = np.asarray(field[:, mask, :], dtype=np.float64)
    valid = np.isfinite(sub)
    numerator = np.nansum(np.where(valid, sub, 0.0) * weights[None, :, :], axis=(1, 2))
    denominator = np.sum(valid * weights[None, :, :], axis=(1, 2))
    denominator = np.where(denominator <= 0.0, np.nan, denominator)
    return numerator / denominator


def phase_design_matrix(phase_deg: np.ndarray, harmonics: int = 2) -> np.ndarray:
    radians = np.deg2rad(np.asarray(phase_deg, dtype=np.float64) % 360.0)
    cols = [np.ones_like(radians)]
    for k in range(1, harmonics + 1):
        cols.append(np.sin(k * radians))
        cols.append(np.cos(k * radians))
    return np.stack(cols, axis=1)


def phase_r2(phase: np.ndarray, values: np.ndarray, harmonics: int = 2) -> float:
    y = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(phase)
    if np.count_nonzero(mask) < 8:
        return float("nan")
    x = phase_design_matrix(phase[mask], harmonics)
    beta, *_ = np.linalg.lstsq(x, y[mask], rcond=None)
    pred = x @ beta
    ss_res = np.sum((y[mask] - pred) ** 2)
    ss_tot = np.sum((y[mask] - np.nanmean(y[mask])) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def bin_by_phase(phase: np.ndarray, series: dict[str, np.ndarray], bins: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    phase = np.asarray(phase, dtype=np.float64) % 360.0
    edges = np.linspace(0.0, 360.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    output = {key: np.full(bins, np.nan, dtype=np.float64) for key in series}
    for idx in range(bins):
        in_bin = (phase >= edges[idx]) & (phase < edges[idx + 1])
        for key, values in series.items():
            mask = in_bin & np.isfinite(values)
            if np.any(mask):
                output[key][idx] = np.nanmean(values[mask])
    return centers, output


def loop_area(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[mask], dtype=np.float64)
    y = np.asarray(y[mask], dtype=np.float64)
    if len(x) < 5:
        return float("nan")
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def branch_gap(phase_centers: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    mask_a = (phase_centers < 180.0) & np.isfinite(x) & np.isfinite(y)
    mask_b = (phase_centers >= 180.0) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask_a) < 4 or np.count_nonzero(mask_b) < 4:
        return float("nan")

    def sorted_branch(x_in: np.ndarray, y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(x_in)
        return x_in[order], y_in[order]

    xa, ya = sorted_branch(x[mask_a], y[mask_a])
    xb, yb = sorted_branch(x[mask_b], y[mask_b])
    lo = max(float(np.nanmin(xa)), float(np.nanmin(xb)))
    hi = min(float(np.nanmax(xa)), float(np.nanmax(xb)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float("nan")
    grid = np.linspace(lo, hi, 120)
    return float(np.nanmean(np.abs(np.interp(grid, xa, ya) - np.interp(grid, xb, yb))))


def clean_field(field: np.ndarray) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float32)
    bad = ~np.isfinite(arr) | (np.abs(arr) > 1e10)
    if np.any(bad):
        arr = arr.copy()
        arr[bad] = np.nan
    return arr


def load_mars(repo_root: Path) -> dict[str, object]:
    model_dir = next((repo_root / "models").rglob("predrnnv2_phasewarp_compare.py")).parent
    sys.path.insert(0, str(model_dir))
    spec = importlib.util.spec_from_file_location("phase_compare_for_hysteresis", model_dir / "predrnnv2_phasewarp_compare.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import predrnnv2_phasewarp_compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with contextlib.redirect_stdout(io.StringIO()):
        feature_cubes, y_raw, phase = module.load_aligned_cube(str(repo_root))

    first_nc = sorted((repo_root / "Dataset" / "OpenMars").glob("*.nc"))[0]
    with nc.Dataset(str(first_nc)) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)

    feature_cubes = {key: clean_field(value) for key, value in feature_cubes.items()}
    feature_cubes["O3"] = clean_field(y_raw)
    return {
        "name": "Mars",
        "phase_label": "Solar longitude Ls",
        "features": feature_cubes,
        "phase": np.asarray(phase, dtype=np.float32) % 360.0,
        "lat": lat,
        "lon": lon,
        "color": MARS_COLOR,
    }


def load_earth(prepared_path: Path) -> dict[str, object]:
    with np.load(prepared_path, allow_pickle=False) as data:
        features = {key: clean_field(data[key]) for key in ("O3", "U", "V", "S", "T")}
        phase = np.asarray(data["season_phase"], dtype=np.float32) % 360.0
        lat = np.asarray(data["lat"], dtype=np.float32)
        lon = np.asarray(data["lon"], dtype=np.float32)
    return {
        "name": "Earth",
        "phase_label": "Annual phase",
        "features": features,
        "phase": phase,
        "lat": lat,
        "lon": lon,
        "color": EARTH_COLOR,
    }


def regional_series(dataset: dict[str, object], region: str) -> dict[str, np.ndarray]:
    bounds = REGIONS[region]
    features = dataset["features"]
    lat = np.asarray(dataset["lat"], dtype=np.float64)
    return {key: area_weighted_mean(value, lat, bounds) for key, value in features.items()}


def regional_binned_z(dataset: dict[str, object], region: str, bins: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    raw = regional_series(dataset, region)
    standardized = {key: zscore(value) for key, value in raw.items()}
    return bin_by_phase(np.asarray(dataset["phase"]), standardized, bins)


def curve_metrics(dataset: dict[str, object], region: str, env_key: str, bins: int) -> dict[str, float]:
    centers, binned = regional_binned_z(dataset, region, bins)
    x = binned[env_key]
    y = binned["O3"]
    return {
        "loop_area": loop_area(x, y),
        "branch_gap": branch_gap(centers, x, y),
    }


def format_axes(ax: plt.Axes) -> None:
    ax.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#aab2bd")


def plot_environment_phase_curves(
    mars: dict[str, object],
    earth: dict[str, object],
    out_path: Path,
    bins: int,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4), sharex=True, sharey=True)
    combos = [
        (mars, "Global"),
        (mars, "NH mid-lat"),
        (earth, "Global"),
        (earth, "NH mid-lat"),
    ]
    for ax, (dataset, region) in zip(axes.reshape(-1), combos):
        centers, binned = regional_binned_z(dataset, region, bins)
        for key in ("T", "S", "U", "V"):
            ax.plot(centers, binned[key], color=VAR_COLORS[key], linewidth=1.8, label=key)
        ax.plot(centers, binned["O3"], color=VAR_COLORS["O3"], linewidth=2.2, linestyle="--", label="O3")
        ax.axhline(0.0, color="#7f8790", linewidth=0.8)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_title(f"{dataset['name']} - {region}", fontsize=10, weight="bold")
        ax.set_xlabel(f"{dataset['phase_label']} (deg)", fontsize=9)
        ax.set_ylabel("Regional mean (z-score)", fontsize=9)
        format_axes(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
    fig.suptitle("Seasonal phase organizes environmental variables, not only ozone", fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def draw_hysteresis_loop(
    ax: plt.Axes,
    centers: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    x_label: str,
) -> None:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    phase = centers[mask]
    points = np.column_stack([x, y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap="twilight", norm=plt.Normalize(0.0, 360.0))
    lc.set_array(phase[:-1])
    lc.set_linewidth(2.2)
    ax.add_collection(lc)
    ax.scatter(x, y, c=phase, cmap="twilight", s=16, edgecolor="none", alpha=0.95)
    if len(x) >= 2:
        ax.annotate(
            "",
            xy=(x[1], y[1]),
            xytext=(x[0], y[0]),
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.2},
        )
    pad_x = max(0.2, 0.08 * (np.nanmax(x) - np.nanmin(x) + 1e-12))
    pad_y = max(0.2, 0.08 * (np.nanmax(y) - np.nanmin(y) + 1e-12))
    ax.set_xlim(np.nanmin(x) - pad_x, np.nanmax(x) + pad_x)
    ax.set_ylim(np.nanmin(y) - pad_y, np.nanmax(y) + pad_y)
    ax.axhline(0.0, color="#7f8790", linewidth=0.8)
    ax.axvline(0.0, color="#7f8790", linewidth=0.8)
    ax.set_title(title, fontsize=10, weight="bold")
    ax.set_xlabel(f"{x_label} (z-score)", fontsize=9)
    ax.set_ylabel("O3 (z-score)", fontsize=9)
    format_axes(ax)
    return lc


def plot_hysteresis_grid(
    dataset: dict[str, object],
    selections: list[tuple[str, str]],
    out_path: Path,
    bins: int,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(11.2, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.04])
    axes = np.asarray(
        [
            [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
            [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
        ]
    )
    cax = fig.add_subplot(gs[:, 2])
    last_lc = None
    for ax, (region, env_key) in zip(axes.reshape(-1), selections):
        centers, binned = regional_binned_z(dataset, region, bins)
        metrics = curve_metrics(dataset, region, env_key, bins)
        title = (
            f"{dataset['name']} {region}: O3 vs {env_key}\n"
            f"area={metrics['loop_area']:.2f}, branch gap={metrics['branch_gap']:.2f}"
        )
        last_lc = draw_hysteresis_loop(ax, centers, binned[env_key], binned["O3"], title, ENV_NAMES[env_key])
    if last_lc is not None:
        cbar = fig.colorbar(last_lc, cax=cax)
        cbar.set_label("Seasonal phase (deg)", fontsize=9)
    fig.suptitle(
        f"{dataset['name']}: ozone-environment hysteresis loops",
        fontsize=12,
        weight="bold",
    )
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_branch_split(
    dataset: dict[str, object],
    out_path: Path,
    bins: int,
    dpi: int,
) -> None:
    selections = [("Global", "S"), ("Global", "T"), ("NH mid-lat", "T"), ("SH mid-lat", "S")]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0))
    for ax, (region, env_key) in zip(axes.reshape(-1), selections):
        centers, binned = regional_binned_z(dataset, region, bins)
        x = binned[env_key]
        y = binned["O3"]
        first = centers < 180.0
        second = centers >= 180.0
        for mask, label, color in [
            (first, "phase 0-180", "#3b82f6"),
            (second, "phase 180-360", "#ef4444"),
        ]:
            valid = mask & np.isfinite(x) & np.isfinite(y)
            order = np.argsort(x[valid])
            ax.plot(x[valid][order], y[valid][order], color=color, linewidth=2.0, label=label)
            ax.scatter(x[valid], y[valid], color=color, s=16, alpha=0.8)
        gap = branch_gap(centers, x, y)
        ax.set_title(f"{region}: same {env_key}, different seasonal branch\nmean branch gap={gap:.2f}", fontsize=10, weight="bold")
        ax.set_xlabel(f"{ENV_NAMES[env_key]} (z-score)", fontsize=9)
        ax.set_ylabel("O3 (z-score)", fontsize=9)
        format_axes(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(
        f"{dataset['name']}: same environmental value can map to different O3 by phase branch",
        fontsize=12,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_summary(
    mars: dict[str, object],
    earth: dict[str, object],
    diagnostics: list[dict[str, object]],
    out_path: Path,
    bins: int,
    dpi: int,
) -> None:
    env_keys = ["T", "S", "U", "V"]
    phase_r2_data = {}
    for dataset in (mars, earth):
        series = regional_series(dataset, "Global")
        phase_r2_data[dataset["name"]] = [phase_r2(np.asarray(dataset["phase"]), zscore(series[key])) for key in env_keys]

    def lookup(planet: str, region: str, env_key: str, metric: str) -> float:
        for row in diagnostics:
            if row["planet"] == planet and row["region"] == region and row["env"] == env_key:
                return float(row[metric])
        return float("nan")

    x = np.arange(len(env_keys))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))

    axes[0].bar(x - width / 2, phase_r2_data["Mars"], width, color=MARS_COLOR, label="Mars")
    axes[0].bar(x + width / 2, phase_r2_data["Earth"], width, color=EARTH_COLOR, label="Earth")
    axes[0].set_xticks(x, env_keys)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Phase explains environmental variables", fontsize=10, weight="bold")
    axes[0].set_ylabel("Global phase-only R2", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    format_axes(axes[0])

    mars_area = [lookup("Mars", "Global", key, "loop_area") for key in env_keys]
    earth_area = [lookup("Earth", "Global", key, "loop_area") for key in env_keys]
    axes[1].bar(x - width / 2, mars_area, width, color=MARS_COLOR, label="Mars")
    axes[1].bar(x + width / 2, earth_area, width, color=EARTH_COLOR, label="Earth")
    axes[1].set_xticks(x, env_keys)
    axes[1].set_title("O3-env loop area", fontsize=10, weight="bold")
    axes[1].set_ylabel("Standardized loop area", fontsize=9)
    format_axes(axes[1])

    mars_gap = [lookup("Mars", "Global", key, "branch_gap") for key in env_keys]
    earth_gap = [lookup("Earth", "Global", key, "branch_gap") for key in env_keys]
    axes[2].bar(x - width / 2, mars_gap, width, color=MARS_COLOR, label="Mars")
    axes[2].bar(x + width / 2, earth_gap, width, color=EARTH_COLOR, label="Earth")
    axes[2].set_xticks(x, env_keys)
    axes[2].set_title("Same env value, branch-separated O3", fontsize=10, weight="bold")
    axes[2].set_ylabel("Mean branch gap", fontsize=9)
    format_axes(axes[2])

    fig.suptitle("Quantifying phase-driven environmental hysteresis", fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def build_diagnostics(mars: dict[str, object], earth: dict[str, object], bins: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in (mars, earth):
        for region in REGIONS:
            for env_key in ("T", "S", "U", "V"):
                metrics = curve_metrics(dataset, region, env_key, bins)
                rows.append(
                    {
                        "planet": dataset["name"],
                        "region": region,
                        "env": env_key,
                        "loop_area": metrics["loop_area"],
                        "branch_gap": metrics["branch_gap"],
                    }
                )
    return rows


def write_outputs(out_dir: Path, rows: list[dict[str, object]]) -> None:
    csv_path = out_dir / "hysteresis_diagnostics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["planet", "region", "env", "loop_area", "branch_gap"])
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / "hysteresis_diagnostics.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mars = load_mars(repo_root)
    earth = load_earth(Path(args.earth_prepared))
    diagnostics = build_diagnostics(mars, earth, args.bins)

    plot_environment_phase_curves(
        mars,
        earth,
        out_dir / "01_environment_variables_by_phase.png",
        args.bins,
        args.dpi,
    )
    plot_hysteresis_grid(
        mars,
        [("Global", "S"), ("Global", "T"), ("NH mid-lat", "T"), ("SH mid-lat", "S")],
        out_dir / "02_mars_o3_environment_hysteresis_loops.png",
        args.bins,
        args.dpi,
    )
    plot_hysteresis_grid(
        earth,
        [("Global", "S"), ("Global", "T"), ("NH mid-lat", "S"), ("NH mid-lat", "T")],
        out_dir / "03_earth_o3_environment_hysteresis_loops.png",
        args.bins,
        args.dpi,
    )
    plot_branch_split(
        mars,
        out_dir / "04_mars_same_env_branch_split.png",
        args.bins,
        args.dpi,
    )
    plot_summary(
        mars,
        earth,
        diagnostics,
        out_dir / "05_hysteresis_strength_summary.png",
        args.bins,
        args.dpi,
    )
    write_outputs(out_dir, diagnostics)

    print(f"Saved hysteresis figures to: {out_dir}")
    for planet, region, env_key in [
        ("Mars", "Global", "S"),
        ("Mars", "Global", "T"),
        ("Mars", "NH mid-lat", "T"),
        ("Earth", "Global", "S"),
        ("Earth", "NH mid-lat", "S"),
    ]:
        row = next(r for r in diagnostics if r["planet"] == planet and r["region"] == region and r["env"] == env_key)
        print(
            f"{planet} {region} O3-{env_key}: "
            f"loop area={row['loop_area']:.3f}, branch gap={row['branch_gap']:.3f}"
        )


if __name__ == "__main__":
    main()
