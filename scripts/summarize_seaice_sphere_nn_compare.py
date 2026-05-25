from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(r"E:\AAOzone")
EXP = ROOT / "Dataset" / "sea_ice" / "experiments" / "sphere_nn_compare"
LEADS = (1, 7, 14, 30)


def load_metrics(lead: int) -> dict:
    path = EXP / f"seaice_raw_vs_sphere_nn_w14_h{lead}_metrics.json"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    rows = []
    for lead in LEADS:
        data = load_metrics(lead)
        for subset in ("all", "miz"):
            for branch in ("persistence", "raw_nn", "sphere_nn"):
                metric = data["metrics"][branch][subset]
                rows.append(
                    {
                        "window": data["metadata"]["window"],
                        "horizon": lead,
                        "subset": subset,
                        "branch": branch,
                        "rmse": metric["rmse"],
                        "mae": metric["mae"],
                        "r2": metric["r2"],
                        "smape": metric["smape"],
                    }
                )

    csv_path = EXP / "seaice_raw_vs_sphere_nn_all_horizons_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=("window", "horizon", "subset", "branch", "rmse", "mae", "r2", "smape"),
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

    md_path = EXP / "seaice_raw_vs_sphere_nn_experiment_report.md"
    lines = [
        "# Sea-Ice Raw-NN vs SPHERE-NN Controlled Experiment",
        "",
        "## Setup",
        "",
        "- Dataset: NSIDC/NOAA G02202 Arctic SIC aligned with local MERRA2 T2M and SWGDN.",
        "- Inputs: past 14 days of SIC, MERRA2 SWGDN, and MERRA2 T2M.",
        "- Targets: future SIC over 1, 7, 14, and 30 days.",
        "- Split: train/validation from 2020; held-out test from 2021-01-01 onward.",
        "- Backbone: identical compact temporal CNN for Raw_NN and SPHERE_NN.",
        "- Difference: SPHERE_NN inserts a learnable annual-phase front-end before the same backbone.",
        "- Metrics are computed on valid Arctic cells and on marginal ice-zone cells.",
        "",
        "## All Valid Cells",
        "",
        "| Horizon | Persistence RMSE | Raw_NN RMSE | SPHERE_NN RMSE | Raw R2 | SPHERE R2 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for lead in LEADS:
        data = load_metrics(lead)
        m = data["metrics"]
        lines.append(
            "| {lead} | {p_rmse:.6f} | {r_rmse:.6f} | {s_rmse:.6f} | {r_r2:.6f} | {s_r2:.6f} |".format(
                lead=lead,
                p_rmse=m["persistence"]["all"]["rmse"],
                r_rmse=m["raw_nn"]["all"]["rmse"],
                s_rmse=m["sphere_nn"]["all"]["rmse"],
                r_r2=m["raw_nn"]["all"]["r2"],
                s_r2=m["sphere_nn"]["all"]["r2"],
            )
        )

    lines.extend(
        [
            "",
            "## Marginal Ice Zone",
            "",
            "| Horizon | Persistence RMSE | Raw_NN RMSE | SPHERE_NN RMSE | Raw R2 | SPHERE R2 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lead in LEADS:
        data = load_metrics(lead)
        m = data["metrics"]
        lines.append(
            "| {lead} | {p_rmse:.6f} | {r_rmse:.6f} | {s_rmse:.6f} | {r_r2:.6f} | {s_r2:.6f} |".format(
                lead=lead,
                p_rmse=m["persistence"]["miz"]["rmse"],
                r_rmse=m["raw_nn"]["miz"]["rmse"],
                s_rmse=m["sphere_nn"]["miz"]["rmse"],
                r_r2=m["raw_nn"]["miz"]["r2"],
                s_r2=m["sphere_nn"]["miz"]["r2"],
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "In this controlled neural experiment, SPHERE_NN does not outperform Raw_NN on the sea-ice dataset. "
            "The result is useful as a boundary case: Arctic SIC has strong temporal persistence, and the current "
            "two-year, early-2021 test setup lets a direct neural backbone exploit recent SIC very effectively. "
            "Therefore this experiment should not be used as evidence that SPHERE generalizes to sea ice. It is "
            "better framed as an external stress test showing that seasonal phase modulation is not automatically "
            "beneficial when the target is dominated by short-term persistence and when the training period is short.",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"csv={csv_path}")
    print(f"report={md_path}")


if __name__ == "__main__":
    main()
