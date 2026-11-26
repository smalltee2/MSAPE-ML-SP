#!/usr/bin/env python3
"""
Download AgERA5 daily temperature (tmean/tmax/tmin) from the Copernicus CDS
(dataset "sis-agrometeorological-indicators") for the MSAPE-ML-SP pipeline.

Domain : Asia (55N-15S, 60E-150E) - edit AREA below if needed
Period : 1981-2014 (edit YEARS below)
Output : inputs/ag_era5/{tmean,tmax,tmin}/<daily .nc files>
         (the layout the preprocessor's era5_dir/era5_variables expect)

Setup (same account/token as the CMIP6 script):
  pip install "cdsapi>=0.7.2"
  ~/.cdsapirc ->  url: https://cds.climate.copernicus.eu/api
                  key: <YOUR-TOKEN>
  Accept the dataset licence on the CDS page once.

Run:
  python scripts/download_agera5_cds.py                 # everything
  python scripts/download_agera5_cds.py --stat tmax --year 1999
  python scripts/download_agera5_cds.py --dry-run
"""

import argparse
import sys
import zipfile
from pathlib import Path

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# pipeline subdir -> CDS statistic for variable '2m_temperature'
STATISTICS = {
    'tmean': '24_hour_mean',
    'tmax':  '24_hour_maximum',
    'tmin':  '24_hour_minimum',
}

YEARS = list(range(1981, 2015))     # 1981-2014 (training period)
AREA = [55, 60, -15, 150]           # [North, West, South, East] - Asia
VERSION = '1_1'                     # matches your existing final-v1.1 files
                                    # ('2_0' = current AgERA5 version; do not
                                    # mix versions within one archive)
OUT_ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "ag_era5"
TMP_DIR = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "downloads_cds"

MONTHS = [f'{m:02d}' for m in range(1, 13)]
DAYS = [f'{d:02d}' for d in range(1, 32)]

# ----------------------------------------------------------------------


def build_request(stat: str, year: int) -> dict:
    return {
        'variable': '2m_temperature',
        'statistic': stat,
        'year': str(year),
        'month': MONTHS,
        'day': DAYS,
        'version': VERSION,
        'area': AREA,
    }


def already_done(dest: Path, year: int) -> bool:
    """A year counts as done when ~a full year of daily files is present."""
    if not dest.exists():
        return False
    return len(list(dest.glob(f"*_{year}[0-1][0-9][0-3][0-9]_*.nc"))) >= 360


def unzip_into(zip_path: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith('.nc'):
                z.extract(name, dest)
                n += 1
    return n


def main():
    p = argparse.ArgumentParser(
        description="Download AgERA5 daily temperatures from the CDS")
    p.add_argument('--stat', choices=list(STATISTICS),
                   help='only this statistic (tmean/tmax/tmin)')
    p.add_argument('--year', type=int, help='only this year')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    stats = ({args.stat: STATISTICS[args.stat]} if args.stat else STATISTICS)
    years = [args.year] if args.year else YEARS

    tasks = [(sub, cds_stat, y)
             for sub, cds_stat in stats.items() for y in years]
    print(f"{len(tasks)} statistic x year requests "
          f"(area N{AREA[0]} W{AREA[1]} S{AREA[2]} E{AREA[3]}, "
          f"AgERA5 v{VERSION.replace('_', '.')})\n")

    if args.dry_run:
        for sub, cds_stat, y in tasks:
            print(f"  {sub:6s} ({cds_stat:16s}) {y}")
        return 0

    import cdsapi
    c = cdsapi.Client()
    TMP_DIR.mkdir(exist_ok=True)
    ok, skipped, failed = [], [], []

    for sub, cds_stat, y in tasks:
        dest = OUT_ROOT / sub
        label = f"{sub}/{y}"
        if already_done(dest, y):
            print(f"SKIP  {label} (year already complete)")
            skipped.append(label)
            continue

        zip_path = TMP_DIR / f"agera5_{sub}_{y}.zip"
        print(f"GET   {label} ...")
        try:
            c.retrieve('sis-agrometeorological-indicators',
                       build_request(cds_stat, y), str(zip_path))
            n = unzip_into(zip_path, dest)
            zip_path.unlink(missing_ok=True)
            print(f"OK    {label}: {n} daily file(s) -> {dest}")
            ok.append(label)
        except Exception as e:
            print(f"FAIL  {label}: {e}")
            failed.append((label, str(e)))

    print("\n" + "=" * 60)
    print(f"done: {len(ok)} year-batches downloaded, "
          f"{len(skipped)} skipped, {len(failed)} failed")
    if failed:
        print("\nFailed (re-run the script - completed years are skipped):")
        for label, msg in failed:
            print(f"  {label}: {msg[:100]}")
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
