from __future__ import annotations

import glob
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from scipy.interpolate import interp1d


ROOT = Path(__file__).resolve().parents[1]
OPENMARS_DIR = ROOT / "Dataset" / "OpenMars"
MCDALL_DIR = ROOT / "Dataset" / "MCDALL"
OUT_BASE = ROOT / "figures" / "figure1_motivation_nonstationarity_sci"

BRANCHES = (
    ("Ls 0-90", 0.0, 90.0, "#0072B2"),
    ("Ls 90-180", 90.0, 180.0, "#D55E00"),
    ("Ls 180-270", 180.0, 270.0, "#009E73"),
    ("Ls 270-360", 270.0, 360.0, "#CC79A7"),
)


def natural_sort_key(text: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", str(text))]


def clean_array(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    array[~np.isfinite(array) | (np.abs(array) > 1e10)] = np.nan
    return array


def unwrap_ls(ls: np.ndarray) -> np.ndarray:
    ls = np.asarray(ls, dtype=np.float32)
    out = ls.copy()
    offset = 0.0
    for idx in range(1, len(out)):
        if ls[idx] < ls[idx - 1] - 180.0:
            offset += 360.0
        out[idx] = ls[idx] + offset
    return out


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float32)
    mids = 0.5 * (centers[:-1] + centers[1:])
    edges = np.empty(len(centers) + 1, dtype=np.float32)
    edges[1:-1] = mids
    edges[0] = centers[0] - (mids[0] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - mids[-1])
    return edges


def expand_sol_ls(ls_sol: np.ndarray, hours: int) -> np.ndarray:
    ls_sol = np.asarray(ls_sol, dtype=np.float32)
    expanded = np.empty(len(ls_sol) * hours, dtype=np.float32)
    for idx, ls_start in enumerate(ls_sol):
        if idx < len(ls_sol) - 1:
            ls_end = float(ls_sol[idx + 1])
            if ls_end < ls_start:
                ls_end += 360.0
        elif len(ls_sol) > 1:
            step = float(ls_sol[-1] - ls_sol[-2])
            if step < 0:
                step += 360.0
            ls_end = float(ls_start + step)
        else:
            ls_end = float(ls_start)
        expanded[idx * hours : (idx + 1) * hours] = np.linspace(
            float(ls_start),
            ls_end,
            hours,
            endpoint=False,
            dtype=np.float32,
        )
    return expanded % 360.0


def load_openmars() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(glob.glob(str(OPENMARS_DIR / "*.nc")), key=natural_sort_key)
    if not files:
        raise FileNotFoundError(f"No OpenMars files found in {OPENMARS_DIR}")

    o3_parts: list[np.ndarray] = []
    ls_parts: list[np.ndarray] = []
    lat = None

    for file_path in files:
        with nc.Dataset(file_path) as ds:
            if lat is None:
                lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            o3_parts.append(clean_array(ds.variables["o3col"][:]))
            ls_name = "Ls" if "Ls" in ds.variables else "ls"
            ls_parts.append(np.asarray(ds.variables[ls_name][:], dtype=np.float32))

    assert lat is not None
    o3 = np.concatenate(o3_parts, axis=0)
    ls = np.concatenate(ls_parts, axis=0)

    lat_order = np.argsort(lat)
    return o3[:, lat_order, :], unwrap_ls(ls), lat[lat_order], ls % 360.0


def load_mcd_time_axis() -> np.ndarray:
    ls_parts: list[np.ndarray] = []
    for file_path in sorted(MCDALL_DIR.glob("MCD_MY*_Lat-90-90_real.nc"), key=natural_sort_key):
        with nc.Dataset(file_path) as ds:
            hours = len(ds.dimensions["hour"])
            ls_name = "Ls" if "Ls" in ds.variables else "ls"
            ls_parts.append(expand_sol_ls(ds.variables[ls_name][:], hours))
    if not ls_parts:
        raise FileNotFoundError(f"No MCDALL files found in {MCDALL_DIR}")
    return unwrap_ls(np.concatenate(ls_parts, axis=0))


def load_aligned_mcd_variable(name: str, target_ls: np.ndarray, mcd_ls: np.ndarray) -> np.ndarray:
    parts: list[np.ndarray] = []
    for file_path in sorted(MCDALL_DIR.glob("MCD_MY*_Lat-90-90_real.nc"), key=natural_sort_key):
        with nc.Dataset(file_path) as ds:
            values = clean_array(ds.variables[name][:])
            sols, hours, lat_size, lon_size = values.shape
            parts.append(values.reshape(sols * hours, lat_size, lon_size))
    source = np.concatenate(parts, axis=0)
    interpolator = interp1d(
        mcd_ls,
        source,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=False,
    )
    aligned = interpolator(target_ls).astype(np.float32)
    del source
    return aligned


def binned_zonal_mean(o3: np.ndarray, ls_mod: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.arange(0.0, 365.0, 5.0, dtype=np.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    zonal = np.nanmean(o3, axis=2)
    heat = np.full((len(lat), len(centers)), np.nan, dtype=np.float32)
    for idx in range(len(centers)):
        mask = (ls_mod >= edges[idx]) & (ls_mod < edges[idx + 1])
        if np.any(mask):
            heat[:, idx] = np.nanmean(zonal[mask], axis=0)
    return edges, centers, heat


def median_by_bins(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = 300) -> tuple[np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(centers), np.nan, dtype=np.float32)
    for idx in range(len(centers)):
        mask = (x >= edges[idx]) & (x < edges[idx + 1]) & np.isfinite(y)
        if int(np.count_nonzero(mask)) >= min_count:
            med[idx] = np.nanmedian(y[mask])
    return centers, med


def make_panel_response(
    ax: mpl.axes.Axes,
    x: np.ndarray,
    y: np.ndarray,
    ls_mod: np.ndarray,
    edges: np.ndarray,
    xlabel: str,
) -> None:
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    ls_mod = ls_mod[finite]
    for label, start, end, color in BRANCHES:
        branch = (ls_mod >= start) & (ls_mod < end)
        bx, by = median_by_bins(x[branch], y[branch], edges)
        ax.plot(
            bx,
            by,
            color=color,
            lw=1.35,
            marker="o",
            ms=2.4,
            mfc="white",
            mew=0.7,
            label=label,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Median O$_3$ column")
    ax.grid(True, color="#D9D9D9", lw=0.35, alpha=0.75)


def conditional_ls_curve(
    o3: np.ndarray,
    temp: np.ndarray,
    solar: np.ndarray,
    wind_speed: np.ndarray,
    ls_mod: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, dict[str, tuple[float, float]]]:
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)
    flat_wind = wind_speed.reshape(-1)
    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)

    valid = np.isfinite(flat_o3) & np.isfinite(flat_temp) & np.isfinite(flat_solar) & np.isfinite(flat_wind)
    ranges = {
        "T": (165.0, 178.0),
        "S": (510.0, 715.0),
        "W": (19.0, 41.0),
    }
    mask = (
        valid
        & (flat_temp >= ranges["T"][0])
        & (flat_temp <= ranges["T"][1])
        & (flat_solar >= ranges["S"][0])
        & (flat_solar <= ranges["S"][1])
        & (flat_wind >= ranges["W"][0])
        & (flat_wind <= ranges["W"][1])
    )

    edges = np.arange(0.0, 361.0, 20.0, dtype=np.float32)
    centers, med = median_by_bins(flat_ls[mask], flat_o3[mask], edges, min_count=50)
    return centers, med, int(np.count_nonzero(mask)), ranges


def add_panel_label(ax: mpl.axes.Axes, label: str, title: str) -> None:
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.set_title(title, loc="left", fontsize=8.3, fontweight="bold", pad=3.0)


def style_axes(ax: mpl.axes.Axes) -> None:
    ax.tick_params(direction="out", length=2.5, width=0.55, pad=2.0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#333333")


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.labelsize": 7.5,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 180,
            "savefig.dpi": 600,
        }
    )

    print("Loading OpenMars...")
    o3, ls_cont, lat, ls_mod = load_openmars()
    print(f"OpenMars: o3={o3.shape}, Ls={float(np.nanmin(ls_mod)):.2f}-{float(np.nanmax(ls_mod)):.2f}")

    print("Loading and aligning MCD variables...")
    mcd_ls = load_mcd_time_axis()
    temp = load_aligned_mcd_variable("Temperature", ls_cont, mcd_ls)
    solar = load_aligned_mcd_variable("Solar_Flux_DN", ls_cont, mcd_ls)
    u_wind = load_aligned_mcd_variable("U_Wind", ls_cont, mcd_ls)
    v_wind = load_aligned_mcd_variable("V_Wind", ls_cont, mcd_ls)
    wind_speed = np.sqrt(u_wind * u_wind + v_wind * v_wind).astype(np.float32)
    del u_wind, v_wind

    print("Computing binned summaries...")
    ls_edges, _, heat = binned_zonal_mean(o3, ls_mod, lat)
    lat_edges = centers_to_edges(lat)

    flat_ls = np.broadcast_to(ls_mod[:, None, None], o3.shape).reshape(-1)
    flat_o3 = o3.reshape(-1)
    flat_temp = temp.reshape(-1)
    flat_solar = solar.reshape(-1)

    temp_edges = np.linspace(*np.nanpercentile(flat_temp[np.isfinite(flat_temp)], [1, 99]), 18)
    solar_edges = np.linspace(*np.nanpercentile(flat_solar[np.isfinite(flat_solar)], [1, 99]), 18)
    cond_x, cond_y, cond_n, cond_ranges = conditional_ls_curve(o3, temp, solar, wind_speed, ls_mod)

    fig = plt.figure(figsize=(7.2, 5.35))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.985,
        bottom=0.085,
        top=0.965,
        wspace=0.30,
        hspace=0.36,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    vmin, vmax = np.nanpercentile(heat, [2, 99.5])
    mesh = ax_a.pcolormesh(ls_edges, lat_edges, heat, cmap="viridis", shading="auto", vmin=vmin, vmax=vmax)
    for xpos, text in ((0, "0"), (90, "90"), (180, "180"), (270, "270")):
        ax_a.axvline(xpos, color="white", lw=0.55, ls="--", alpha=0.72)
        ax_a.text(xpos + 3, 79, f"Ls={text}$^\\circ$", color="white", fontsize=6.3, va="top")
    cbar = fig.colorbar(mesh, ax=ax_a, pad=0.015, fraction=0.046)
    cbar.set_label("O$_3$ column")
    cbar.ax.tick_params(labelsize=6.7, length=2.2, width=0.45)
    cbar.outline.set_linewidth(0.45)
    ax_a.set_xlim(0, 360)
    ax_a.set_ylim(-90, 90)
    ax_a.set_xlabel("Solar longitude, Ls (deg)")
    ax_a.set_ylabel("Latitude (deg)")
    add_panel_label(ax_a, "(a)", "Seasonal migration of zonal-mean O$_3$")

    make_panel_response(
        ax_b,
        flat_temp,
        flat_o3,
        flat_ls,
        temp_edges,
        "Temperature (K)",
    )
    add_panel_label(ax_b, "(b)", "Nonstationary O$_3$-temperature response")
    ax_b.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.5, columnspacing=0.8)

    make_panel_response(
        ax_c,
        flat_solar,
        flat_o3,
        flat_ls,
        solar_edges,
        "Downward solar flux")
    add_panel_label(ax_c, "(c)", "Nonstationary O$_3$-solar response")
    ax_c.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.5, columnspacing=0.8)

    season_spans = (
        (0, 90, "#E8F1F8"),
        (90, 180, "#F7EBDD"),
        (180, 270, "#E7F2EE"),
        (270, 360, "#F4E8F0"),
    )
    for start, end, color in season_spans:
        ax_d.axvspan(start, end, color=color, alpha=0.85, lw=0)
    ax_d.plot(cond_x, cond_y, color="#404040", lw=1.45, marker="o", ms=2.6, mfc="white", mew=0.75)
    ax_d.set_xlim(0, 360)
    ax_d.set_xlabel("Solar longitude, Ls (deg)")
    ax_d.set_ylabel("Conditional median O$_3$ column")
    ax_d.grid(True, color="#D9D9D9", lw=0.35, alpha=0.75)
    range_text = (
        f"n={cond_n:,}; T {cond_ranges['T'][0]:.1f}-{cond_ranges['T'][1]:.1f} K; "
        f"S {cond_ranges['S'][0]:.0f}-{cond_ranges['S'][1]:.0f}; "
        f"|V| {cond_ranges['W'][0]:.1f}-{cond_ranges['W'][1]:.1f}"
    )
    ax_d.text(0.02, 0.97, range_text, transform=ax_d.transAxes, ha="left", va="top", fontsize=5.9, color="#555555")
    add_panel_label(ax_d, "(d)", "Residual Ls dependence after conditioning")

    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_axes(ax)

    OUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        out_path = OUT_BASE.with_suffix(suffix)
        fig.savefig(out_path, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
