"""Plot Earth MERRA-2 hysteresis loops for all four study regions.

The figure uses the same regional averaging, phase binning, z-score scaling,
and loop diagnostics as visualize_phase_hysteresis_env.py.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import visualize_phase_hysteresis_env as hyst


REGION_ORDER = ["Global", "Equatorial", "NH mid-lat", "SH mid-lat"]
ENV_ORDER = ["S", "T"]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prepared = (
        repo_root
        / "Dataset"
        / "MERRA2"
        / "processed"
        / "merra2_models_train_daily_8to2_train_full2020.npz"
    )
    out_dir = repo_root / "figures" / "phase_hysteresis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "06_earth_four_region_o3_s_t_hysteresis_loops.png"

    earth = hyst.load_earth(prepared)
    fig = plt.figure(figsize=(11.8, 14.0), constrained_layout=True)
    gs = fig.add_gridspec(len(REGION_ORDER), 3, width_ratios=[1.0, 1.0, 0.045])
    cax = fig.add_subplot(gs[:, 2])

    last_lc = None
    for row, region in enumerate(REGION_ORDER):
        for col, env_key in enumerate(ENV_ORDER):
            ax = fig.add_subplot(gs[row, col])
            centers, binned = hyst.regional_binned_z(earth, region, bins=72)
            metrics = hyst.curve_metrics(earth, region, env_key, bins=72)
            env_label = hyst.ENV_NAMES[env_key]
            title = (
                f"{region}: O3 vs {env_key}\n"
                f"area={metrics['loop_area']:.2f}, branch gap={metrics['branch_gap']:.2f}"
            )
            last_lc = hyst.draw_hysteresis_loop(
                ax,
                centers,
                binned[env_key],
                binned["O3"],
                title,
                env_label,
            )
            ax.set_aspect("auto")
            if col == 1:
                ax.set_ylabel("")

    if last_lc is not None:
        cbar = fig.colorbar(last_lc, cax=cax)
        cbar.set_label("Annual phase (deg)", fontsize=9)

    fig.suptitle(
        "Earth MERRA-2 regional ozone-environment hysteresis loops",
        fontsize=13,
        weight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(out_path)


if __name__ == "__main__":
    main()
