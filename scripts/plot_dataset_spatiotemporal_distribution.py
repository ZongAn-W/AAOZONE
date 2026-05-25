from __future__ import annotations

import glob
import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
OPENMARS_DIR = ROOT / "Dataset" / "OpenMars"
OUT = ROOT / "figures" / "dataset_spatiotemporal_distribution.png"
OVERLEAF_OUT = ROOT / "overleaf_一稿V3" / "figures" / "figure_11.png"


def natural_sort_key(text: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", text)]


def clean_array(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    array[~np.isfinite(array) | (np.abs(array) > 1e10)] = np.nan
    return array


def unwrap_ls(ls: np.ndarray) -> np.ndarray:
    ls = np.asarray(ls, dtype=np.float32)
    unwrapped = ls.copy()
    offset = 0.0
    for idx in range(1, len(ls)):
        if ls[idx] < ls[idx - 1] - 180.0:
            offset += 360.0
        unwrapped[idx] = ls[idx] + offset
    return unwrapped


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(len(centers) + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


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


def style_map_axis(ax, x_ticks: list[float], y_ticks: list[float]) -> None:
    ax.set_facecolor("#0B1320")
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels(format_degree_ticks(x_ticks, "lon"))
    ax.set_yticklabels(format_degree_ticks(y_ticks, "lat"))
    ax.grid(color="white", linestyle="--", linewidth=0.55, alpha=0.18)
    ax.tick_params(labelsize=8.2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)
        spine.set_edgecolor("#243447")


def draw_smoothed_panel(
    ax,
    field: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    cmap,
    vmin: float,
    vmax: float,
    contour_levels: np.ndarray | None,
    interpolation: str = "nearest",
):
    masked = np.ma.masked_invalid(field)
    extent = [float(x_edges[0]), float(x_edges[-1]), float(y_edges[0]), float(y_edges[-1])]
    image = ax.imshow(
        masked,
        extent=extent,
        origin="lower",
        aspect="auto",
        interpolation=interpolation,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    if contour_levels is not None and np.isfinite(masked).any():
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        ax.contour(
            x_centers,
            y_centers,
            masked,
            levels=contour_levels,
            colors="black",
            linewidths=0.34,
            alpha=0.30,
        )
    return image


def sync_to_overleaf(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def load_openmars() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(glob.glob(str(OPENMARS_DIR / "*.nc")), key=natural_sort_key)
    if not files:
        raise FileNotFoundError(f"No OpenMars NetCDF files found in {OPENMARS_DIR}")

    o3_parts: list[np.ndarray] = []
    ls_parts: list[np.ndarray] = []
    my_parts: list[np.ndarray] = []
    lat = None
    lon = None

    for file_path in files:
        with nc.Dataset(file_path) as ds:
            if lat is None:
                lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
                lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
            o3_parts.append(clean_array(ds.variables["o3col"][:]))
            ls_parts.append(np.asarray(ds.variables["Ls"][:], dtype=np.float32))
            my_parts.append(np.asarray(ds.variables["MY"][:], dtype=np.int16))

    assert lat is not None and lon is not None
    o3 = np.concatenate(o3_parts, axis=0)
    ls = np.concatenate(ls_parts, axis=0)
    my = np.concatenate(my_parts, axis=0)

    lat_order = np.argsort(lat)
    lat = lat[lat_order]
    o3 = o3[:, lat_order, :]
    return o3, ls, my, lat, lon


def binned_latitude_time(
    o3: np.ndarray,
    ls_cont: np.ndarray,
    lat: np.ndarray,
    bin_width: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(np.floor(np.nanmin(ls_cont) / bin_width) * bin_width, np.nanmax(ls_cont) + bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    zonal = np.nanmean(o3, axis=2)
    heat = np.full((len(lat), len(centers)), np.nan, dtype=np.float32)

    for idx in range(len(centers)):
        if idx == len(centers) - 1:
            mask = (ls_cont >= edges[idx]) & (ls_cont <= edges[idx + 1])
        else:
            mask = (ls_cont >= edges[idx]) & (ls_cont < edges[idx + 1])
        if np.any(mask):
            heat[:, idx] = np.nanmean(zonal[mask], axis=0)

    return edges, heat


def add_year_regions(ax, ls_cont: np.ndarray, my: np.ndarray) -> None:
    years = sorted(np.unique(my))
    colors = ["#EAF2F8", "#FDF2E9", "#E8F6F3"]
    for idx, year in enumerate(years):
        mask = my == year
        if not np.any(mask):
            continue
        start = float(np.nanmin(ls_cont[mask]))
        end = float(np.nanmax(ls_cont[mask]))
        ax.axvspan(start, end, color=colors[idx % len(colors)], alpha=0.95, lw=0)
        ax.text(
            0.5 * (start + end),
            0.96,
            f"MY{int(year)}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9.4,
            color="#30445A",
            fontweight="bold",
        )


def main() -> None:
    o3, ls, my, lat, lon = load_openmars()
    ls_cont = unwrap_ls(ls)
    global_mean = np.nanmean(o3, axis=(1, 2))
    mean_map = np.nanmean(o3, axis=0)
    std_map = np.nanstd(o3, axis=0)
    ls_edges, lat_ls = binned_latitude_time(o3, ls_cont, lat)

    lon_edges = centers_to_edges(lon)
    lat_edges = centers_to_edges(lat)
    ozone_cmap = build_ozone_cmap()
    variability_cmap = plt.get_cmap("inferno").copy()
    variability_cmap.set_bad("#0C111B")

    lt_vmin, lt_vmax = np.nanpercentile(lat_ls, [1.5, 99.0])
    mean_vmin, mean_vmax = np.nanpercentile(mean_map, [1.5, 98.5])
    std_vmin, std_vmax = np.nanpercentile(std_map, [2.0, 98.5])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 320,
        }
    )

    fig = plt.figure(figsize=(14.4, 9.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.82, 1.0], hspace=0.08, wspace=0.08)
    ax0 = fig.add_subplot(grid[0, 0])
    ax1 = fig.add_subplot(grid[0, 1])
    ax2 = fig.add_subplot(grid[1, 0])
    ax3 = fig.add_subplot(grid[1, 1])

    add_year_regions(ax0, ls_cont, my)
    ax0.set_facecolor("#F7F9FC")
    ax0.plot(ls_cont, global_mean, color="#0A5EA8", lw=1.75)
    ax0.fill_between(ls_cont, global_mean, np.nanmin(global_mean), color="#3B82C4", alpha=0.10)
    ax0.scatter(ls_cont[::90], global_mean[::90], s=12, color="#0A5EA8", alpha=0.60)
    ax0.set_title("A  Temporal coverage and global mean O3", loc="left", fontweight="bold", fontsize=12.5)
    ax0.set_xlabel("Unwrapped solar longitude Ls (deg)")
    ax0.set_ylabel("Global mean O3 column")
    ax0.grid(True, lw=0.50, alpha=0.20)
    ax0.set_xlim(float(np.nanmin(ls_cont)), float(np.nanmax(ls_cont)))
    for spine in ax0.spines.values():
        spine.set_linewidth(0.85)
        spine.set_edgecolor("#C7D3E0")

    mesh1 = draw_smoothed_panel(
        ax1,
        lat_ls,
        ls_edges,
        lat_edges,
        cmap=ozone_cmap,
        vmin=float(lt_vmin),
        vmax=float(lt_vmax),
        contour_levels=None,
        interpolation="nearest",
    )
    cbar1 = fig.colorbar(mesh1, ax=ax1, pad=0.010, fraction=0.046)
    cbar1.set_label("O3 column")
    cbar1.ax.tick_params(labelsize=8.0)
    for x in [90, 180, 270, 360]:
        ax1.axvline(x, color="white", lw=0.9, ls="--", alpha=0.42)
    ax1.set_title("B  Latitude-season evolution of zonal mean O3", loc="left", fontweight="bold", fontsize=12.5)
    ax1.set_xlabel("Unwrapped solar longitude Ls (deg)")
    ax1.set_ylabel("Latitude")
    ax1.set_xlim(float(np.nanmin(ls_edges)), float(np.nanmax(ls_edges)))
    ax1.set_ylim(float(np.nanmin(lat_edges)), float(np.nanmax(lat_edges)))
    ax1.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    ax1.set_yticklabels(format_degree_ticks([-90, -60, -30, 0, 30, 60, 90], "lat"))
    ax1.tick_params(labelsize=8.2)
    for spine in ax1.spines.values():
        spine.set_linewidth(0.85)
        spine.set_edgecolor("#243447")

    mesh2 = draw_smoothed_panel(
        ax2,
        mean_map,
        lon_edges,
        lat_edges,
        cmap=ozone_cmap,
        vmin=float(mean_vmin),
        vmax=float(mean_vmax),
        contour_levels=None,
        interpolation="nearest",
    )
    cbar2 = fig.colorbar(mesh2, ax=ax2, pad=0.010, fraction=0.046)
    cbar2.set_label("Mean O3 column")
    cbar2.ax.tick_params(labelsize=8.0)
    ax2.set_title("C  Time-mean horizontal O3 distribution", loc="left", fontweight="bold", fontsize=12.5)
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    ax2.set_xlim(float(np.nanmin(lon_edges)), float(np.nanmax(lon_edges)))
    ax2.set_ylim(float(np.nanmin(lat_edges)), float(np.nanmax(lat_edges)))
    style_map_axis(ax2, [-180, -120, -60, 0, 60, 120, 180], [-60, -30, 0, 30, 60])

    mesh3 = draw_smoothed_panel(
        ax3,
        std_map,
        lon_edges,
        lat_edges,
        cmap=variability_cmap,
        vmin=float(std_vmin),
        vmax=float(std_vmax),
        contour_levels=None,
        interpolation="nearest",
    )
    cbar3 = fig.colorbar(mesh3, ax=ax3, pad=0.010, fraction=0.046)
    cbar3.set_label("Temporal std. of O3 column")
    cbar3.ax.tick_params(labelsize=8.0)
    ax3.set_title("D  Spatial pattern of temporal variability", loc="left", fontweight="bold", fontsize=12.5)
    ax3.set_xlabel("Longitude")
    ax3.set_ylabel("Latitude")
    ax3.set_xlim(float(np.nanmin(lon_edges)), float(np.nanmax(lon_edges)))
    ax3.set_ylim(float(np.nanmin(lat_edges)), float(np.nanmax(lat_edges)))
    style_map_axis(ax3, [-180, -120, -60, 0, 60, 120, 180], [-60, -30, 0, 30, 60])

    fig.suptitle("Spatiotemporal distribution of the OpenMars ozone dataset", fontsize=17, fontweight="bold")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    sync_to_overleaf(OUT, OVERLEAF_OUT)

    print(f"Saved {OUT}")
    print(f"Synced {OVERLEAF_OUT}")
    print(f"time_steps={o3.shape[0]}, lat={o3.shape[1]}, lon={o3.shape[2]}")
    print(f"MY{int(np.min(my))}-MY{int(np.max(my))}; Ls range={float(np.nanmin(ls)):.2f}-{float(np.nanmax(ls)):.2f}")


if __name__ == "__main__":
    main()
