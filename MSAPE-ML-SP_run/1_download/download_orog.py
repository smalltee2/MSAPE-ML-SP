#!/usr/bin/env python3
"""
Driver orography (Oct 25 audit, Tum approved the download): the surface height each driver's near-surface fields are
valid at. The physics core lapses temperature from it (v7h) and the Kuo builder turns psl into surface pressure with it.

  MERRA-2   M2C0NXASM (const_2d_asm_Nx, PHIS [m2 s-2]) from GES DISC via earthaccess and ~/.netrc
  CMIP6     fx orog [m] of the member and grid each daily driver uses:
            MRI-ESM2-0 r1i1p1f1 gn, EC-Earth3 r1i1p1f1 gr, ACCESS-CM2 r1i1p1f1 gn, CNRM-CM6-1 r1i1p1f2 gr
            (ESGF CEDA index; every HTTPServer replica tried; sha256 checked)

Writes /Volumes/Output_new/MSAPE-ML-SP/inputs/orog/ (raw files, untouched). Usage (bc-np126 env):
    python 1_download/download_orog.py
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import urllib.request
from pathlib import Path

OUT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "orog"
INDEX = "https://esgf.ceda.ac.uk/esg-search/search"
GCM = {"MRI-ESM2-0": ("r1i1p1f1", "gn"), "EC-Earth3": ("r1i1p1f1", "gr"),
       "ACCESS-CM2": ("r1i1p1f1", "gn"), "CNRM-CM6-1": ("r1i1p1f2", "gr")}
log = logging.getLogger("orog")


def esgf(model, member, grid):
    q = (f"{INDEX}?type=File&project=CMIP6&source_id={model}&variable_id=orog&table_id=fx&experiment_id=historical"
         f"&member_id={member}&grid_label={grid}&latest=true&format=application%2Fsolr%2Bjson&limit=20"
         f"&fields=title,url,checksum,checksum_type")
    docs = json.load(urllib.request.urlopen(q, timeout=120))["response"]["docs"]
    if not docs:
        raise SystemExit(f"no ESGF orog record for {model} {member} {grid}")
    title = docs[0]["title"]; dst = OUT / title
    if dst.exists():
        log.info("%s exists", title); return
    for d in docs:
        sha = d["checksum"][0]
        for u in (x.split("|")[0] for x in d["url"] if x.endswith("HTTPServer")):
            tmp = dst.with_suffix(".part")
            try:
                urllib.request.urlretrieve(u, tmp)
            except Exception as e:             # noqa: BLE001 - try the next replica
                log.warning("failed %s: %s", u, e); continue
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
                log.warning("checksum mismatch %s", u); tmp.unlink(); continue
            tmp.rename(dst); log.info("ok %s (sha256 verified)", title); return
    raise SystemExit(f"could not download {title}")


def merra2():
    import earthaccess
    dst = OUT / "MERRA2_101.const_2d_asm_Nx.00000000.nc4"
    if dst.exists():
        log.info("%s exists", dst.name); return
    earthaccess.login(strategy="netrc", persist=False)
    res = earthaccess.search_data(short_name="M2C0NXASM")
    if not res:
        raise SystemExit("M2C0NXASM not found in the CMR catalogue")
    files = earthaccess.download(res[:1], local_path=str(OUT))
    got = [Path(f) for f in files]
    if not got or not got[0].exists():
        raise SystemExit("M2C0NXASM download failed")
    if got[0].name != dst.name:
        got[0].rename(dst)
    log.info("ok %s (%d bytes)", dst.name, dst.stat().st_size)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    for m, (mem, g) in GCM.items():
        esgf(m, mem, g)
    merra2()
    return 0


if __name__ == "__main__":
    sys.exit(main())
