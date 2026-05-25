#!/usr/bin/env python3
"""Download and extract ozone fields from official MCD scenario packages.

This script fetches the MCD addon tarballs for specific Martian years from
the official LMD download directory and extracts the monthly-mean NetCDF
files that contain ozone variables. In this package, the ozone-bearing files
are the *_me.nc products (for example MY29_01_me.nc and
MY29_01_thermo_var_me.nc); the *_sd.nc files do not include ozone.

The extracted files are stored under:
    Dataset/MCD_O3/MYxx/<original netcdf files>

Default years are MY29-MY31, which matches the user request for the missing
three years.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://www-mars.lmd.jussieu.fr/MCD_pro/32590/addons"
DEFAULT_OUTPUT_DIR = ROOT / "Dataset" / "MCD_O3"
DEFAULT_TMP_DIR = ROOT / ".tmp" / "mcd_o3"
DEFAULT_YEARS = [29, 30, 31]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MCD addon packages and extract ozone NetCDF files."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Official MCD addon directory URL.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory that will receive the extracted ozone files.",
    )
    parser.add_argument(
        "--tmp-dir",
        default=str(DEFAULT_TMP_DIR),
        help="Temporary directory for downloaded tarballs.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=DEFAULT_YEARS,
        help="Martian years to download.",
    )
    return parser.parse_args()


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists() and dst.stat().st_size > 1_000_000_000:
        print(f"Using existing archive {dst}")
        return

    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        cmd = [
            curl,
            "-L",
            "--fail",
            "--show-error",
            "--retry",
            "5",
            "--retry-delay",
            "10",
            "--continue-at",
            "-",
            "--output",
            str(dst),
            url,
        ]
        subprocess.run(cmd, check=True)
        return

    from urllib.request import Request, urlopen

    req = Request(url, headers={"User-Agent": "AAOzone-MCD-ozone-downloader/1.0"})
    with urlopen(req) as response, dst.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def has_ozone(member_name: str) -> bool:
    lower = member_name.lower()
    return lower.endswith("_me.nc")


def extract_ozone_files(archive: Path, output_dir: Path) -> int:
    extracted = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not has_ozone(member.name):
                continue

            rel_path = Path(member.name)
            parts = rel_path.parts
            try:
                my_index = next(i for i, part in enumerate(parts) if part.startswith("MY"))
            except StopIteration:
                continue

            target_path = output_dir / parts[my_index] / Path(*parts[my_index + 1 :])
            target_path.parent.mkdir(parents=True, exist_ok=True)

            source = tar.extractfile(member)
            if source is None:
                continue
            with target_path.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            extracted += 1
    return extracted


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tmp_dir = Path(args.tmp_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for year in args.years:
        tar_name = f"MY{year:02d}.tar.gz"
        url = f"{args.base_url}/{tar_name}"
        archive = tmp_dir / tar_name
        print(f"Downloading {url}")
        download_file(url, archive)
        print(f"Extracting ozone files from {tar_name}")
        count = extract_ozone_files(archive, output_dir)
        print(f"  extracted {count} ozone NetCDF files")
        total += count

    print(f"Done. Extracted {total} ozone NetCDF files into {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
