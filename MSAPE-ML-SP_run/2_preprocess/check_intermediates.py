"""
Audit intermediate/ for the stale-truncation defect.

A regridded GCM field has no legitimate missing data: CMIP6 output is defined
everywhere, and the raw downloads span the whole of Asia, so interpolating onto
the MSEA target box must fill every cell. Any NaN in a gcm_*_regridded.nc is
therefore evidence that the file was produced from a source cropped more
tightly than the current one - i.e. it predates the widened CDS AREA and was
kept by skip_existing.

  python scripts/check_intermediates.py                 # fast: NaN census
  python scripts/check_intermediates.py --deep          # also re-regrid the
                                                        # raw source and diff

Exit code 1 if any file is stale, so it can gate a regeneration script.
"""
import argparse, glob, os, re, sys
import numpy as np, xarray as xr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

DEF_INT = __import__("os").environ.get("MSAPE_INTERMEDIATE", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/intermediate")
DEF_RAW = __import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP") + "/inputs/cmip6"


def first_slice(path, var=None):
    d = xr.open_dataset(path)
    v = d[var] if var and var in d.data_vars else d[list(d.data_vars)[0]]
    a = v.isel(time=0).values if "time" in v.dims else v.values
    d.close()
    return np.asarray(a)


# Minimum plausible time-axis length. A 360_day calendar is the shortest
# CMIP6 calendar, so anything below these is a file that stopped early - the
# drive on this machine has dropped mid-write before, and a file that stops
# in 2063 opens, has a current stamp, and a finite first slice.
_MIN_STEPS = {
    ("historical", "daily"): 34 * 360, ("historical", "monthly"): 34 * 12,
    ("ssp",        "daily"): 86 * 360, ("ssp",        "monthly"): 86 * 12,
}


def axis_check(path, var, scen):
    """(n_time, min_expected, last_slice_finite_count, stamp)."""
    d = xr.open_dataset(path)
    v = d[var] if var in d.data_vars else d[list(d.data_vars)[0]]
    n = int(v.sizes.get("time", 0))
    last = int(np.isfinite(np.asarray(v.isel(time=-1).values)).sum()) \
        if n else 0
    stamp = d.attrs.get("msape_input_stamp", "")
    d.close()
    kind = "monthly" if var.endswith("_mon") else "daily"
    key = ("historical" if scen == "historical" else "ssp", kind)
    return n, _MIN_STEPS[key], last, stamp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--intermediate", default=DEF_INT)
    p.add_argument("--raw", default=DEF_RAW)
    p.add_argument("--deep", action="store_true",
                   help="re-regrid each raw source and compare cell counts")
    p.add_argument("--models", default="",
                   help="comma-separated: audit only these members, so a "
                        "stale file from a member no longer in the ensemble "
                        "cannot block a run that never reads it")
    a = p.parse_args()
    only = {m.strip() for m in a.models.split(",") if m.strip()}

    stale, ok = [], []
    files = sorted(glob.glob(os.path.join(a.intermediate,
                                          "gcm_*_regridded.nc")))
    if not files:
        print(f"no gcm_*_regridded.nc under {a.intermediate}")
        return 2

    print(f"{'file':52s} {'finite':>8s} {'total':>8s} {'missing':>9s} "
          f"{'n_time':>7s}  status")
    print("-" * 102)
    for f in files:
        m = re.match(r"gcm_(.+?)_(\w+?)_(historical|ssp\d+)_regridded\.nc$",
                     os.path.basename(f))
        if not m:
            continue
        model, var, scen = m.groups()
        if only and model not in only:
            continue
        arr = first_slice(f, var)
        fin = int(np.isfinite(arr).sum())
        tot = int(arr.size)
        miss = tot - fin
        n, nmin, last, stamp = axis_check(f, var, scen)
        why = []
        if miss > 0:
            why.append("truncated source")
        if n < nmin:
            why.append(f"short axis {n}<{nmin}")
        if last < fin:
            why.append(f"last slice {last}/{fin} finite")
        if not stamp:
            why.append("no stamp")
        bad = bool(why)
        (stale if bad else ok).append((f, model, var, scen, fin, tot))
        print(f"{os.path.basename(f):52s} {fin:8d} {tot:8d} {miss:9d} {n:7d}  "
              f"{('STALE - ' + '; '.join(why)) if bad else 'ok'}")

    print()
    print(f"  {len(ok)} complete, {len(stale)} stale")

    if stale:
        models = sorted({s[1] for s in stale})
        variables = sorted({s[2] for s in stale})
        scens = sorted({s[3] for s in stale})
        print(f"  affected models    : {', '.join(models)}")
        print(f"  affected variables : {', '.join(variables)}")
        print(f"  affected scenarios : {', '.join(scens)}")
        print("\n  physics files inherit this mask, so every matching")
        print("  gcm_<model>_<var>_<scen>_physics.nc is stale too.")

    if a.deep and stale:
        print("\ndeep check - re-regridding raw sources (first file per member):")
        from src.preprocessing import regrid_to_target
        seen = set()
        for f, model, var, scen, fin, tot in stale:
            if (model, var) in seen:
                continue
            seen.add((model, var))
            cand = sorted(glob.glob(
                os.path.join(a.raw, model, "**", f"*{var}*.nc"), recursive=True))
            if not cand:
                print(f"  {model}/{var}: no raw source found under {a.raw}")
                continue
            d = xr.open_dataset(cand[0])
            v = d[var] if var in d.data_vars else d[list(d.data_vars)[0]]
            r = regrid_to_target(v.isel(time=slice(0, 1)), 0.1,
                                 4.5, 25.0, 92.0, 110.0)
            fresh = int(np.isfinite(np.asarray(r.isel(time=0))).sum())
            print(f"  {model}/{var}: stored {fin} -> fresh regrid {fresh} "
                  f"(recovers {fresh - fin} cells)")
            d.close()

    # obs files legitimately carry a land mask; report, never flag
    print("\nobs files (land mask is expected - reported, not flagged):")
    for f in sorted(glob.glob(os.path.join(a.intermediate,
                                           "obs_*_regridded.nc"))):
        arr = first_slice(f)
        print(f"  {os.path.basename(f):40s} finite={int(np.isfinite(arr).sum()):6d}"
              f" / {arr.size}")

    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
