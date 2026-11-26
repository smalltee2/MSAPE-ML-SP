#!/usr/bin/env python3
"""
Daily CMIP6 fields that CDS does not carry, from ESGF (public, no login).

Any CMIP6 model/member (--model, --member; default MRI-ESM2-0 r1i1p1f1), any daily
variables (--vars). Oct 18: added for EC-Earth3, ACCESS-CM2, CNRM-CM6-1 (gap 1). CDS holds no daily near-surface wind components for any CMIP6 model
(1_download/cds_constraints.json, Sep 22); every v5 model takes daily uas/vas
as inputs and the Kuo source is built from them.

    python 1_download/download_esgf_day.py check                 # what ESGF holds, sizes; no download
    python 1_download/download_esgf_day.py fetch                 # download, verify, crop, merge
    python 1_download/download_esgf_day.py fetch --experiment historical

For each variable x experiment: the ESGF files overlapping the period
(historical 1981-2014, ssp 2015-2100) are downloaded one at a time to
<staging>, checksum-verified (sha256/md5 from the index), cropped to the
same box as the CDS downloads (N55 W60 S-15 E150, whole Asia) and that
period, and merged into ONE file in the layout preprocessing reads:

    /Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6/mri-esm2-0/uas/
        uas_day_MRI-ESM2-0_historical_r1i1p1f1_gn_19810101-20141231.nc

The global file is deleted once its crop is written, so the staging area
never holds more than one global file (~1-4 GB). Resumable: finished
outputs are skipped, partial downloads continue (HTTP Range), finished crops
are kept. Several index nodes and every replica URL are tried in turn.
Standard library + xarray only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

MODEL, MEMBER, TABLE = "MRI-ESM2-0", "r1i1p1f1", "day"     # defaults; --model / --member override
VARS = ("uas", "vas")
EXPERIMENTS = {"historical": (1981, 2014), "ssp245": (2015, 2100), "ssp585": (2015, 2100)}
AREA = {"lat": (-15.0, 55.0), "lon": (60.0, 150.0)}          # same box as the CDS downloads
OUT_ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "cmip6"
STAGE = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "downloads_esgf"
INDEX_NODES = (
    "https://esgf-data.dkrz.de/esg-search/search",
    "https://esgf.ceda.ac.uk/esg-search/search",
    "https://esgf-node.ipsl.upmc.fr/esg-search/search",
    "https://esgf-node.ornl.gov/esgf-1-5-bridge",
    "https://esgf.nci.org.au/esg-search/search",
)
DATES = re.compile(r"_(\d{8})-(\d{8})\.nc$")
UA = {"User-Agent": "MSAPE-ML-SP/1.0 (research download)"}


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def search(var: str, exp: str) -> list:
    """File records for one variable/experiment from EVERY index node, merged by file name, each with
    every replica's HTTP URL. Index nodes differ (Oct 18: DKRZ listed 18 of 165 EC-Earth3 historical
    uas years, CEDA all), so no node is trusted alone. Retracted files are dropped. When a file name
    exists as a "latest" version it is used; otherwise the non-latest replica is kept (ACCESS-CM2 ssp585
    psl 2015-2100 exists only as latest=False replicas of version 1, not retracted)."""
    q = {"project": "CMIP6", "source_id": MODEL, "experiment_id": exp, "variant_label": MEMBER,  # set in main()
         "table_id": TABLE, "variable_id": var, "type": "File",
         "distrib": "true", "format": "application/solr+json", "limit": "2000",
         "fields": "title,url,checksum,checksum_type,size,data_node,instance_id,latest,retracted,version"}
    files, answered, errs = {}, [], []
    for node in INDEX_NODES:
        try:
            d = json.loads(_get(node + "?" + urllib.parse.urlencode(q)))
        except Exception as e:                                     # noqa: BLE001
            errs.append(f"{node}: {type(e).__name__}: {e}")
            continue
        answered.append(node)
        for doc in d.get("response", {}).get("docs", []):
            if str(doc.get("retracted", "false")).lower() == "true":
                continue
            t = doc["title"] if isinstance(doc["title"], str) else doc["title"][0]
            latest = str(doc.get("latest", "true")).lower() == "true"
            rec = files.get(t)
            if rec is None or (latest and not rec["latest"]):
                rec = files[t] = {"title": t, "urls": [], "size": int(doc.get("size", 0)), "checksum": None,
                                  "checksum_type": None, "latest": latest, "index": node}
            elif rec["latest"] and not latest:
                continue
            urls = [u.split("|")[0] for u in doc.get("url", []) if u.endswith("HTTPServer")]
            rec["urls"] += [u for u in urls if u not in rec["urls"]]
            if doc.get("checksum") and not rec["checksum"]:
                rec["checksum"] = doc["checksum"][0] if isinstance(doc["checksum"], list) else doc["checksum"]
                ct = doc.get("checksum_type", ["sha256"])
                rec["checksum_type"] = (ct[0] if isinstance(ct, list) else ct).lower()
    if not answered:
        raise RuntimeError(f"no ESGF index node answered for {var}/{exp} (errors: {errs[-2:]})")
    return sorted(files.values(), key=lambda r: r["title"])


def overlapping(files: list, y0: int, y1: int) -> list:
    out = []
    for f in files:
        m = DATES.search(f["title"])
        if m and int(m.group(1)[:4]) <= y1 and int(m.group(2)[:4]) >= y0:
            out.append(f)
    return out


def _hash(path: Path, kind: str) -> str:
    h = hashlib.new(kind)
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download(rec: dict, dest: Path, tries: int = 4) -> None:
    """Stream to dest.part with resume; verify; rename. Every replica is tried."""
    part = dest.with_suffix(dest.suffix + ".part")
    errs = []
    for url in rec["urls"]:
        for k in range(tries):
            try:
                have = part.stat().st_size if part.exists() else 0
                hdr = dict(UA, **({"Range": f"bytes={have}-"} if have else {}))
                req = urllib.request.Request(url, headers=hdr)
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as fh:
                    if have and r.status != 206:          # server ignored Range: restart
                        fh.seek(0); fh.truncate()
                    t0, n = time.time(), 0
                    for b in iter(lambda: r.read(1 << 22), b""):
                        fh.write(b); n += len(b)
                        if n % (1 << 28) < (1 << 22):
                            done = have + n
                            print(f"      {done / 1e9:6.2f} / {rec['size'] / 1e9:.2f} GB  "
                                  f"{n / 1e6 / max(time.time() - t0, 1e-3):5.1f} MB/s", flush=True)
                if rec["size"] and part.stat().st_size != rec["size"]:
                    raise IOError(f"size {part.stat().st_size} != index {rec['size']}")
                if rec["checksum"]:
                    got = _hash(part, rec["checksum_type"] or "sha256")
                    if got != rec["checksum"]:
                        part.unlink()
                        raise IOError(f"{rec['checksum_type']} mismatch")
                part.rename(dest)
                return
            except Exception as e:                                 # noqa: BLE001
                errs.append(f"{urllib.parse.urlparse(url).netloc}: {type(e).__name__}: {e}")
                time.sleep(min(60, 5 * 2 ** k))
    raise RuntimeError(f"{rec['title']}: every replica failed; last errors: {errs[-3:]}")


def crop(src: Path, dst: Path, var: str, y0: int, y1: int) -> None:
    import xarray as xr
    with xr.open_dataset(src) as ds:
        lat = ds["lat"].values
        lat_sl = slice(*AREA["lat"]) if lat[0] < lat[-1] else slice(*AREA["lat"][::-1])
        sub = ds[[var]].sel(lat=lat_sl, lon=slice(*AREA["lon"]))
        yrs = sub["time"].dt.year
        sub = sub.sel(time=(yrs >= y0) & (yrs <= y1))
        sub.attrs = dict(ds.attrs, msape_crop=f"lat {AREA['lat']} lon {AREA['lon']} years {y0}-{y1}",
                         msape_source_file=src.name)
        tmp = dst.with_suffix(".tmp.nc")
        sub.load().to_netcdf(tmp, encoding={var: {"zlib": True, "complevel": 4, "dtype": "float32"}})
        tmp.rename(dst)


def merge(parts: list, out: Path, var: str) -> None:
    import xarray as xr
    dss = [xr.open_dataset(p) for p in parts]          # crops are small; no dask needed
    try:
        ds = xr.concat(dss, "time").sortby("time")
        ds = ds.isel(time=~ds.get_index("time").duplicated())
        ds.attrs = dict(dss[0].attrs, msape_source_file=", ".join(d.attrs.get("msape_source_file", "") for d in dss))
        tmp = out.with_suffix(".tmp.nc")
        ds.load().to_netcdf(tmp, encoding={var: {"zlib": True, "complevel": 4, "dtype": "float32"}})
    finally:
        for d in dss:
            d.close()
    tmp.rename(out)


def main() -> int:
    global MODEL, MEMBER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("check", "fetch"))
    ap.add_argument("--experiment", choices=list(EXPERIMENTS), nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--vars", nargs="+", default=list(VARS))
    ap.add_argument("--keep-global", action="store_true", help="do not delete global files after cropping")
    ap.add_argument("--model", default=MODEL, help="CMIP6 source_id, e.g. EC-Earth3, ACCESS-CM2, CNRM-CM6-1")
    ap.add_argument("--member", default=MEMBER, help="variant label, e.g. r1i1p1f1 (CNRM-CM6-1: r1i1p1f2)")
    a = ap.parse_args()
    MODEL, MEMBER = a.model, a.member
    mdir = OUT_ROOT / MODEL.lower()          # MODEL set from --model above
    if a.action == "fetch":
        if not OUT_ROOT.exists():
            print(f"{OUT_ROOT} not found - is the Output_new volume mounted?"); return 1
        STAGE.mkdir(parents=True, exist_ok=True)
    total, bad = 0, []
    for exp in a.experiment:
        y0, y1 = EXPERIMENTS[exp]
        for var in a.vars:
            try:
                files = overlapping(search(var, exp), y0, y1)
            except RuntimeError as e:
                print(f"[{var} {exp}] {e}"); bad.append(f"{var}/{exp}"); continue
            gb = sum(f["size"] for f in files) / 1e9
            total += gb
            print(f"[{var} {exp}] {len(files)} file(s), {gb:.1f} GB global "
                  f"({len({u.split('/')[2] for f in files for u in f['urls']})} data node(s), index {files[0]['index'] if files else '-'})")
            for f in files:
                print(f"      {f['title']}  {f['size'] / 1e9:.2f} GB  replicas {len(f['urls'])}")
            if not files:
                bad.append(f"{var}/{exp}"); continue
            if a.action == "check":
                continue
            grid = re.search(r"_(g[nmr]\w*)_\d{8}", files[0]["title"]).group(1)    # gn / gr / gr1 from the ESGF file name
            out = mdir / var / f"{var}_day_{MODEL}_{exp}_{MEMBER}_{grid}_{y0}0101-{y1}1231.nc"
            if out.exists():
                print(f"      done already: {out.name}"); continue
            out.parent.mkdir(parents=True, exist_ok=True)
            crops = []
            for f in files:
                c = STAGE / f"crop_{f['title']}"
                if not c.exists():
                    g = STAGE / f["title"]
                    if not g.exists():
                        print(f"   downloading {f['title']}", flush=True)
                        download(f, g)
                    crop(g, c, var, y0, y1)
                    if not a.keep_global:
                        os.remove(g)
                crops.append(c)
            merge(crops, out, var)
            print(f"   wrote {out}")
    print(f"\n{'checked' if a.action == 'check' else 'fetched'}: {total:.1f} GB global in total"
          + (f"; PROBLEMS: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
