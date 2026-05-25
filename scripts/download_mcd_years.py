#!/usr/bin/env python3
"""Download the official MCD 6.1 archive and extract selected Martian years.

Defaulting to MY27-MY31 keeps the request aligned with the existing AAOzone
data layout, but the year list and target directory are configurable.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_URL = "https://www-mars.lmd.jussieu.fr/MCD_pro/32590/MCD_6.1.tar.gz"
DEFAULT_ARCHIVE_PATH = ROOT / ".tmp" / "MCD_6.1.tar.gz"
DEFAULT_OUTPUT_DIR = ROOT / "Dataset" / "MCD27_31"
DEFAULT_YEARS = [27, 28, 29, 30, 31]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official MCD archive and extract selected Martian years."
    )
    parser.add_argument(
        "--source-url",
        default=DEFAULT_SOURCE_URL,
        help="Official archive URL to download.",
    )
    parser.add_argument(
        "--archive-path",
        default=str(DEFAULT_ARCHIVE_PATH),
        help="Where to store the downloaded archive.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory that will receive the extracted year folders.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=DEFAULT_YEARS,
        help="Martian years to extract.",
    )
    return parser.parse_args()


def download_archive(source_url: str, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)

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
            str(archive_path),
            source_url,
        ]
        subprocess.run(cmd, check=True)
        return

    from urllib.request import Request, urlopen

    req = Request(source_url, headers={"User-Agent": "AAOzone-MCD-downloader/1.0"})
    with urlopen(req) as response, archive_path.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def member_year_and_relpath(member_name: str, year_names: set[str]) -> tuple[str | None, Path | None]:
    parts = Path(member_name).parts
    for idx, part in enumerate(parts):
        if part in year_names:
            return part, Path(*parts[idx:])
    for idx, part in enumerate(parts):
        for year_name in year_names:
            if part.startswith(f"{year_name}_"):
                return year_name, Path(year_name) / Path(parts[-1])
    return None, None


def extract_years(archive_path: Path, output_dir: Path, years: list[int]) -> None:
    year_names = {f"MY{year:02d}" for year in years}
    output_dir.mkdir(parents=True, exist_ok=True)

    found_years: set[str] = set()
    extracted_files = 0

    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue

            year_name, rel_path = member_year_and_relpath(member.name, year_names)
            if year_name is None or rel_path is None:
                continue

            target_path = output_dir / rel_path
            target_path.parent.mkdir(parents=True, exist_ok=True)

            source = tar.extractfile(member)
            if source is None:
                continue

            with target_path.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)

            found_years.add(year_name)
            extracted_files += 1
            if extracted_files % 100 == 0:
                print(f"Extracted {extracted_files} files...")

    missing_years = [year for year in year_names if year not in found_years]
    if missing_years:
        raise RuntimeError(
            "The archive did not contain all requested years: " + ", ".join(sorted(missing_years))
        )

    print(f"Done. Extracted {extracted_files} files into {output_dir}")


def main() -> int:
    args = parse_args()
    archive_path = Path(args.archive_path)
    output_dir = Path(args.output_dir)

    print(f"Downloading MCD archive to {archive_path}")
    download_archive(args.source_url, archive_path)
    print("Extracting requested Martian years...")
    extract_years(archive_path, output_dir, args.years)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
