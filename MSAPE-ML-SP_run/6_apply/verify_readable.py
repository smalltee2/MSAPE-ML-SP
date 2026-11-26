"""
Nov 9: full-read check of NetCDF outputs (every variable read to the end). check_outputs.py opens files (header only) and
passed six files on the USB drive whose data chunks were corrupt (HDF error -101). Exit 1 and list the unreadable files.
Env piml.  python 6_apply/verify_readable.py <dir> [<dir> ...]
"""
import sys
from pathlib import Path

import netCDF4

bad = []
n = 0
for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.nc")):
        if f.name.startswith("._") or f.name.endswith(".tmp.nc"):
            continue
        n += 1
        try:
            with netCDF4.Dataset(f) as nc:
                for v in nc.variables.values():
                    v[:]
        except Exception as e:
            bad.append(f"{f}: {str(e)[:80]}")
print(f"{n} files read, {len(bad)} unreadable")
for b in bad:
    print("  " + b)
sys.exit(1 if bad else 0)
