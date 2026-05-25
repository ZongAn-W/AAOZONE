from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(r"E:\AAOzone")
EXP = ROOT / "Dataset" / "BeijingAirQuality" / "experiments" / "sphere_nn_compare"
HORIZONS = (6, 24, 48)
WINDOW = 48


def load_metrics(horizon: int) -> dict:
    path = EXP / f"beijing_o3_raw_vs_sphere_w{WINDOW}_h{horizon}_metrics.json"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    rows = []
    for horizon in HORIZONS:
        data = load_metrics(horizon)
        for branch in ("persistence", "raw_nn", "sphere_nn"):
            m = data["metrics"][branch]
            rows.append(
                {
                    "window_hours": WINDOW,
                    "horizon_hours": horizon,
                    "branch": branch,
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "r2": m["r2"],
                    "smape": m["smape"],
                }
            )

    csv_path = EXP / "beijing_o3_raw_vs_sphere_all_horizons_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=("window_hours", "horizon_hours", "branch", "rmse", "mae", "r2", "smape"),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "rmse": f"{row['rmse']:.6f}",
                    "mae": f"{row['mae']:.6f}",
                    "r2": f"{row['r2']:.6f}",
                    "smape": f"{row['smape']:.6f}",
                }
            )

    md_path = EXP / "beijing_o3_raw_vs_sphere_experiment_report.md"
    lines = [
        "# Beijing O3 Raw-NN vs SPHERE-NN Controlled Experiment",
        "",
        "## Setup",
        "",
        "- Dataset: UCI Beijing Multi-Site Air Quality, 12 stations, hourly records from 2013-03-01 to 2017-02-28.",
        "- Target: future O3 at all 12 stations.",
        "- Inputs: past 48 hours of O3, TEMP, PRES, DEWP, RAIN, WSPM, wind-x, and wind-y.",
        "- Split: train targets before 2016-01-01; validation from 2016-01-01 to 2016-06-30; held-out test from 2016-07-01 onward.",
        "- Raw_NN: features go directly into the shared temporal-station CNN backbone.",
        "- SPHERE_NN: features plus annual phase go through a station-wise learnable SPHERE front-end before the same backbone.",
        "",
        "## Results",
        "",
        "| Horizon | Persistence RMSE | Raw_NN RMSE | SPHERE_NN RMSE | Raw R2 | SPHERE R2 | RMSE gain | R2 gain |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        data = load_metrics(horizon)
        m = data["metrics"]
        lines.append(
            "| {h} | {p_rmse:.6f} | {r_rmse:.6f} | {s_rmse:.6f} | {r_r2:.6f} | {s_r2:.6f} | {gain:.6f} | {r2_gain:.6f} |".format(
                h=horizon,
                p_rmse=m["persistence"]["rmse"],
                r_rmse=m["raw_nn"]["rmse"],
                s_rmse=m["sphere_nn"]["rmse"],
                r_r2=m["raw_nn"]["r2"],
                s_r2=m["sphere_nn"]["r2"],
                gain=m["raw_nn"]["rmse"] - m["sphere_nn"]["rmse"],
                r2_gain=m["sphere_nn"]["r2"] - m["raw_nn"]["r2"],
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "SPHERE_NN does not improve the 6-hour O3 forecast, where short-term continuity and diurnal variation are still highly informative. "
            "For the 24-hour and 48-hour horizons, SPHERE_NN slightly lowers RMSE and improves R2 over the same Raw_NN backbone. "
            "This is more compatible with the SPHERE hypothesis than the sea-ice result: the benefit appears when the task moves beyond near-term persistence and begins to rely more on seasonal modulation of the O3-meteorology relationship. "
            "The gain is modest, so it should be reported as a preliminary external diagnostic rather than as a main benchmark claim.",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"csv={csv_path}")
    print(f"report={md_path}")


if __name__ == "__main__":
    main()
