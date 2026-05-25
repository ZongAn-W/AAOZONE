"""
Download a small MERRA-2 pilot dataset from NASA GES DISC.

The script discovers granule URLs through NASA CMR and downloads selected
MERRA-2 products into Dataset/MERRA2/raw/. NASA Earthdata Login credentials are
required for the actual file download. Put them in your local netrc file or set
EARTHDATA_USERNAME and EARTHDATA_PASSWORD in the shell environment.
"""

import argparse
import http.cookiejar
import json
import netrc
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from getpass import getpass
from urllib.parse import urlencode, urlparse
from urllib.error import URLError
from urllib.request import (
    HTTPBasicAuthHandler,
    HTTPCookieProcessor,
    Request,
    build_opener,
    install_opener,
)


CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
EARTHDATA_HOST = "urs.earthdata.nasa.gov"
PRODUCTS = {
    "chm": {
        "short_name": "M2T1NXCHM",
        "description": "Ozone and carbon monoxide diagnostics; use TO3 for total column ozone.",
    },
    "slv": {
        "short_name": "M2T1NXSLV",
        "description": "Single-level meteorology; use U10M, V10M, and T2M.",
    },
    "rad": {
        "short_name": "M2T1NXRAD",
        "description": "Radiation diagnostics; use SWGDN.",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Download a small MERRA-2 pilot dataset from NASA GES DISC.")
    parser.add_argument("--start-date", default="2020-01-01", help="First date, YYYY-MM-DD.")
    parser.add_argument("--end-date", default="2020-01-07", help="Last date, YYYY-MM-DD, inclusive.")
    parser.add_argument("--output-dir", default=os.path.join("Dataset", "MERRA2", "raw"))
    parser.add_argument(
        "--products",
        default="chm,slv,rad",
        help="Comma-separated product aliases: chm, slv, rad.",
    )
    parser.add_argument("--version", default=None, help="Optional CMR version filter, e.g. 5.12.4.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-only", action="store_true", help="Only list discovered URLs.")
    parser.add_argument("--download-attempts", type=int, default=4, help="Python-level retry attempts per file.")
    parser.add_argument(
        "--download-backend",
        choices=("auto", "curl", "urllib"),
        default="auto",
        help="Use curl for Earthdata downloads when available; urllib is kept as a fallback.",
    )
    parser.add_argument("--username", default=os.environ.get("EARTHDATA_USERNAME"))
    parser.add_argument("--password", default=os.environ.get("EARTHDATA_PASSWORD"))
    parser.add_argument(
        "--ask-password",
        action="store_true",
        help="Prompt for Earthdata password in the terminal. Do not use this in shared logs.",
    )
    return parser.parse_args()


def parse_date(text):
    return datetime.strptime(text, "%Y-%m-%d").date()


def iter_dates(start, end):
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)


def build_temporal(start, end):
    return f"{start.isoformat()}T00:00:00Z,{end.isoformat()}T23:59:59Z"


def split_products(text):
    requested = [item.strip().lower() for item in text.split(",") if item.strip()]
    invalid = [item for item in requested if item not in PRODUCTS]
    if invalid:
        raise ValueError(f"Unsupported products: {invalid}. Expected subset of {tuple(PRODUCTS)}.")
    return requested


def get_netrc_login():
    try:
        auth = netrc.netrc().authenticators(EARTHDATA_HOST)
    except (FileNotFoundError, netrc.NetrcParseError):
        return None
    if not auth:
        return None
    login, _, password = auth
    return login, password


def get_netrc_path():
    candidates = []
    home = os.path.expanduser("~")
    if home:
        candidates.extend([os.path.join(home, ".netrc"), os.path.join(home, "_netrc")])
    userprofile = os.environ.get("USERPROFILE")
    if userprofile:
        candidates.extend([os.path.join(userprofile, ".netrc"), os.path.join(userprofile, "_netrc")])
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def configure_auth(args):
    username = args.username
    password = args.password
    if args.ask_password and username and not password:
        password = getpass("Earthdata password: ")

    if username and password:
        return (username, password), "environment/arguments"

    netrc_auth = get_netrc_login()
    if netrc_auth:
        return netrc_auth, "netrc"

    return None, None


def build_http_opener(auth):
    cookie_jar = http.cookiejar.CookieJar()
    handlers = [HTTPCookieProcessor(cookie_jar)]
    if auth:
        username, password = auth
        password_mgr = HTTPBasicAuthHandler()
        password_mgr.add_password(None, f"https://{EARTHDATA_HOST}", username, password)
        password_mgr.add_password(None, f"http://{EARTHDATA_HOST}", username, password)
        handlers.append(password_mgr)
    opener = build_opener(*handlers)
    opener.addheaders = [("User-Agent", "AAOzone-MERRA2-downloader/1.0")]
    install_opener(opener)
    return opener


def read_json_url(opener, url, params):
    query = urlencode(params)
    request = Request(f"{url}?{query}", headers={"Accept": "application/json"})
    with open_with_retries(opener, request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def open_with_retries(opener, request, timeout, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return opener.open(request, timeout=timeout)
        except URLError:
            if attempt == attempts:
                raise
            wait_seconds = 2 * attempt
            print(f"Network request failed; retrying in {wait_seconds}s ({attempt}/{attempts})...")
            time.sleep(wait_seconds)


def find_data_links(granule_entry):
    links = granule_entry.get("links") or []
    hrefs = []
    for link in links:
        href = link.get("href", "")
        if not href.startswith("http"):
            continue
        lower = href.lower()
        if not (lower.endswith(".nc4") or lower.endswith(".nc")):
            continue
        if "opendap" in lower or "service" in lower:
            continue
        hrefs.append(href)
    return sorted(set(hrefs))


def discover_granules(opener, short_name, start, end, version):
    params = {
        "short_name": short_name,
        "temporal": build_temporal(start, end),
        "page_size": 2000,
        "sort_key": "start_date",
    }
    if version:
        params["version"] = version

    feed = read_json_url(opener, CMR_GRANULES_URL, params).get("feed", {})
    entries = feed.get("entry", [])
    urls = []
    for entry in entries:
        urls.extend(find_data_links(entry))

    urls = sorted(set(urls))
    expected_dates = {day.strftime("%Y%m%d") for day in iter_dates(start, end)}
    urls = [url for url in urls if any(token in os.path.basename(url) for token in expected_dates)]
    return urls


def local_path_for_url(output_dir, product_alias, url):
    parsed = urlparse(url)
    basename = os.path.basename(parsed.path)
    return os.path.join(output_dir, product_alias, basename)


def looks_like_login_page(path):
    try:
        with open(path, "rb") as f:
            head = f.read(2048).lower()
    except OSError:
        return False
    return b"<html" in head and (b"earthdata login" in head or b"urs.earthdata" in head)


def stream_download(opener, url, target_path, overwrite):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path) and os.path.getsize(target_path) > 0 and not overwrite:
        print(f"Skip existing: {target_path}")
        return

    temp_path = target_path + ".part"
    request = Request(url, headers={"User-Agent": "AAOzone-MERRA2-downloader/1.0"})
    with open_with_retries(opener, request, timeout=120) as response:
        content_type = response.headers.get("content-type", "")
        if "text/html" in content_type.lower():
            raise RuntimeError(
                "Download returned an HTML page instead of NetCDF. "
                "Earthdata authorization is probably missing or not approved for GES DISC."
            )

        total = int(response.headers.get("content-length") or 0)
        downloaded = 0
        with open(temp_path, "wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100.0 * downloaded / total
                    print(f"\r  {downloaded / (1024 ** 2):7.1f} / {total / (1024 ** 2):7.1f} MiB ({pct:5.1f}%)", end="")
        print()

    if looks_like_login_page(temp_path):
        os.remove(temp_path)
        raise RuntimeError("Saved response looked like an Earthdata login page; check your credentials.")

    os.replace(temp_path, target_path)
    print(f"Saved: {target_path}")


def stream_download_with_curl(url, target_path, overwrite):
    curl_exe = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_exe:
        raise RuntimeError("curl was requested but curl.exe was not found on PATH.")

    netrc_path = get_netrc_path()
    if not netrc_path:
        raise RuntimeError("curl backend requires a local .netrc or _netrc file.")

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path) and os.path.getsize(target_path) > 0 and not overwrite:
        print(f"Skip existing: {target_path}")
        return

    temp_path = target_path + ".part"
    if os.path.exists(temp_path) and looks_like_login_page(temp_path):
        os.remove(temp_path)

    cookie_path = os.path.join(os.path.expanduser("~"), ".urs_cookies")
    if not os.path.exists(cookie_path):
        open(cookie_path, "a", encoding="utf-8").close()

    command = [
        curl_exe,
        "--fail",
        "--location",
        "--netrc-file",
        netrc_path,
        "--cookie",
        cookie_path,
        "--cookie-jar",
        cookie_path,
        "--retry",
        "5",
        "--retry-all-errors",
        "--retry-delay",
        "5",
        "--speed-limit",
        "1024",
        "--speed-time",
        "180",
        "--continue-at",
        "-",
        "--output",
        temp_path,
        url,
    ]
    print(f"Downloading with curl: {os.path.basename(target_path)}")
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"curl failed with exit code {result.returncode}.")

    if looks_like_login_page(temp_path):
        os.remove(temp_path)
        raise RuntimeError("Saved response looked like an Earthdata login page; check your credentials.")

    os.replace(temp_path, target_path)
    print(f"Saved: {target_path}")


def write_manifest(output_dir, manifest):
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "download_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=True, indent=2)
    print(f"Manifest: {manifest_path}")


def download_with_retries(download_func, url, target_path, overwrite, attempts):
    for attempt in range(1, max(1, attempts) + 1):
        try:
            download_func(url, target_path, overwrite)
            return
        except RuntimeError as exc:
            if attempt >= max(1, attempts):
                raise
            wait_seconds = 5 * attempt
            print(f"Download attempt failed: {exc}")
            print(f"Retrying {os.path.basename(target_path)} in {wait_seconds}s ({attempt}/{attempts})...")
            time.sleep(wait_seconds)


def main():
    args = parse_args()
    start = parse_date(args.start_date)
    end = parse_date(args.end_date)
    if end < start:
        raise ValueError("--end-date must be on or after --start-date.")

    product_aliases = split_products(args.products)
    auth, auth_source = configure_auth(args)
    opener = build_http_opener(auth)

    if not auth_source and not args.list_only:
        print(
            "Earthdata credentials were not found.\n"
            "Create C:\\Users\\<you>\\.netrc or set EARTHDATA_USERNAME/EARTHDATA_PASSWORD.\n"
            "The netrc line should be: machine urs.earthdata.nasa.gov login <username> password <password>",
            file=sys.stderr,
        )
        raise SystemExit(2)

    print(f"Date range: {start} to {end}")
    print(f"Products: {product_aliases}")
    if auth_source:
        print(f"Auth source: {auth_source}")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "products": {},
    }

    for alias in product_aliases:
        short_name = PRODUCTS[alias]["short_name"]
        print(f"\nDiscovering {short_name} ({alias})...")
        urls = discover_granules(opener, short_name, start, end, args.version)
        if not urls:
            raise RuntimeError(f"No downloadable NetCDF URLs found for {short_name}.")

        manifest["products"][alias] = {
            "short_name": short_name,
            "description": PRODUCTS[alias]["description"],
            "urls": urls,
        }

        for url in urls:
            print(url)
            if args.list_only:
                continue
            target_path = local_path_for_url(args.output_dir, alias, url)
            backend = args.download_backend
            if backend == "auto":
                backend = "curl" if shutil.which("curl.exe") or shutil.which("curl") else "urllib"
            if backend == "curl":
                download_with_retries(
                    stream_download_with_curl,
                    url,
                    target_path,
                    args.overwrite,
                    args.download_attempts,
                )
            else:
                stream_download(opener, url, target_path, args.overwrite)

    write_manifest(args.output_dir, manifest)
    print("\nDone.")


if __name__ == "__main__":
    main()
