#!/usr/bin/env python3
"""
Download CMIP6 daily projections from the Copernicus CDS
(https://cds.climate.copernicus.eu, dataset "projections-cmip6")
for the MSAPE-ML-SP pipeline.

Models   : MRI-ESM2-0, EC-Earth3-Veg, CNRM-CM6-1, TaiESM1, MPI-ESM1-2-HR
Variables: pr, tas, tasmax, tasmin (daily)
Runs     : historical (1981-2014), ssp245, ssp585 (2015-2100)
Domain   : Asia (55N-15S, 60E-150E) - edit AREA below if needed

Setup (once):
  1. Register at https://cds.climate.copernicus.eu and accept the
     CMIP6 dataset licence on the dataset page.
  2. pip install "cdsapi>=0.7.2"
  3. Put your API token in ~/.cdsapirc :
         url: https://cds.climate.copernicus.eu/api
         key: <YOUR-TOKEN>

Run:
  python scripts/download_cmip6_cds.py                # everything
  python scripts/download_cmip6_cds.py --model mri_esm2_0 --variable pr
  python scripts/download_cmip6_cds.py --dry-run      # list requests only

Files are unzipped into the pipeline layout the preprocessor expects:
  inputs/cmip6/<model-dir>/<var>/<original CMIP6 filename>.nc
"""

import argparse
import sys
import zipfile
from pathlib import Path

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# CDS request name -> pipeline directory name
# Four-member ensemble, decided 2026-09-22 from the CDS constraints file
# (scripts/parse_cds_constraints.py). Every physics input below is available
# for all three experiments for exactly these four, so the orographic term is
# computed identically across members.
#   dropped cnrm_cm6_1 : daily sfcWind historical-only, daily psl SSP-only -
#                        no uniform daily wind magnitude across periods
#   dropped noresm2_mm : no near-surface wind components at ANY resolution
#                        (CDS and ESGF agree); psl-geostrophic direction is
#                        unreliable in the tropical half of the domain
MODELS = {
    'access_cm2':    'access-cm2',
    'mpi_esm1_2_lr': 'mpi-esm1-2-lr',
    'mri_esm2_0':    'mri-esm2-0',
    'miroc6':        'miroc6',
}

# pipeline variable -> CDS variable name (daily)
VARIABLES = {
    # --- downscaling TARGETS (these four have observational counterparts) ---
    'pr':     'precipitation',
    'tas':    'near_surface_air_temperature',
    'tasmax': 'daily_maximum_near_surface_air_temperature',
    'tasmin': 'daily_minimum_near_surface_air_temperature',

    # --- PHYSICS PREDICTORS (added 2026-09 for the constrained model) -------
    # Not downscaled; they supply the large-scale state the sub-grid physics
    # is conditioned on.
    #
    # uas/vas are the ones that matter. Orographic forcing is the vertical
    # velocity induced by flow over terrain,
    #     w = u . grad(h),
    # which needs the wind VECTOR. The scalar sfcWind carries no direction and
    # cannot distinguish a windward slope from a leeward one, so it cannot
    # express the dominant sub-grid control on precipitation in this domain.
    # Keep sfcWind only as a fallback for members that publish no components.
    # CDS holds NO daily uas/vas for any CMIP6 model (constraints file,
    # 2026-09-22). Route A instead: daily SPEED for magnitude, MONTHLY
    # components for direction,
    #     w ~ |V|_daily * (u_hat_monthly . grad h)
    # Over mainland SEA the flow direction is set by the monsoon and varies
    # slowly (SW May-Oct, NE Nov-Feb) while daily variability is mostly in
    # speed, so this keeps the physics that matters. Daily uas/vas remain
    # defined below for an ESGF-sourced upgrade (Route C) but are not in
    # DEFAULT_DOWNLOAD because CDS will reject them.
    'sfcWind': 'near_surface_wind_speed',
    'uas_mon': 'eastward_near_surface_wind',    # MONTHLY - see RESOLUTION
    'vas_mon': 'northward_near_surface_wind',   # MONTHLY - see RESOLUTION
    'uas':     'eastward_near_surface_wind',    # daily: ESGF only
    'vas':     'northward_near_surface_wind',   # daily: ESGF only
    # Moisture available to the sub-grid circulation (Clausius-Clapeyron term)
    'huss':    'near_surface_specific_humidity',
    # Drives slope/aspect insolation -> sub-grid tasmax structure
    'rsds':    'surface_downwelling_shortwave_radiation',
    # Fallback route to wind DIRECTION when daily uas/vas are absent: the
    # large-scale geostrophic flow follows from the sea-level pressure
    # gradient,  u_g = -(1/f.rho) dp/dy ,  v_g = (1/f.rho) dp/dx ,
    # which is enough to orient u.grad(h). psl has broader daily coverage on
    # CDS than the wind components, so fetch it either way.
    'psl':     'sea_level_pressure',
}

# Variables that are downscaled (have obs targets) vs. supplied as predictors.
TARGET_VARIABLES  = ('pr', 'tas', 'tasmax', 'tasmin')
PHYSICS_VARIABLES = ('sfcWind', 'uas_mon', 'vas_mon', 'uas', 'vas',
                     'huss', 'rsds', 'psl')

# Temporal resolution per pipeline variable; anything absent is daily.
RESOLUTION = {'uas_mon': 'monthly', 'vas_mon': 'monthly'}

# What a plain `download_cmip6_cds.py` fetches. Deliberately NOT all of
# VARIABLES: daily uas/vas/rsds are not on CDS, psl is not needed for Route A,
# and huss is missing for MIROC6's SSPs.
DEFAULT_DOWNLOAD = ('pr', 'tas', 'tasmax', 'tasmin',
                    'sfcWind', 'uas_mon', 'vas_mon')

# CDS experiment name -> (pipeline scenario tag, year range)
EXPERIMENTS = {
    'historical': ('historical', (1981, 2014)),
    'ssp2_4_5':   ('ssp245',     (2015, 2100)),
    'ssp5_8_5':   ('ssp585',     (2015, 2100)),
}

AREA = [55, 60, -15, 150]        # [North, West, South, East] - whole Asia
# ABSOLUTE paths, on the data volume. These were relative to the working
# directory, which meant a download launched from the repo landed in
# ~/Desktop/MSAPE-ML-SP/inputs/cmip6 - on the internal disk, not where
# namelist_preprocess*.yaml `gcm_base_dir` reads from - and already_done()
# looking at that empty directory would have re-downloaded every existing
# target file. Match gcm_base_dir exactly.
OUT_ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "cmip6"
TMP_DIR = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "downloads_cds"  # zip staging

# ----------------------------------------------------------------------


def build_request(cds_var: str, cds_model: str, experiment: str,
                  years, resolution: str = 'daily') -> dict:
    # NOTE: the post-2024 CDS engine rejects the old 'date' range syntax
    # (jobs fail server-side with TypeError) - year/month/day lists are
    # required. Monthly requests must NOT carry a 'day' list.
    req = {
        'temporal_resolution': resolution,
        'experiment': experiment,
        'variable': cds_var,
        'model': cds_model,
        'year': [str(y) for y in years],
        'month': [f'{m:02d}' for m in range(1, 13)],
        'area': AREA,
    }
    if resolution == 'daily':
        req['day'] = [f'{d:02d}' for d in range(1, 32)]
    return req


def fetch(client, label: str, cds_var: str, cds_model: str,
          experiment: str, years: list, dest: Path,
          resolution: str = 'daily') -> int:
    """
    Retrieve one model/variable/experiment. If CDS rejects the request as
    too large, split the year list in half and recurse. Returns the
    number of NetCDF files extracted.
    """
    zip_path = TMP_DIR / (f"{cds_model}_{cds_var}_{resolution}_{experiment}_"
                          f"{years[0]}-{years[-1]}.zip")
    try:
        client.retrieve('projections-cmip6',
                        build_request(cds_var, cds_model, experiment, years,
                                      resolution),
                        str(zip_path))
        n = unzip_into(zip_path, dest)
        zip_path.unlink(missing_ok=True)
        return n
    except Exception as e:
        msg = str(e).lower()
        too_big = any(k in msg for k in ('cost', 'too large', 'limit',
                                         'request is larger'))
        if too_big and len(years) > 5:
            half = len(years) // 2
            print(f"      request too large - splitting "
                  f"{years[0]}-{years[-1]} into two")
            return (fetch(client, label, cds_var, cds_model, experiment,
                          years[:half], dest, resolution)
                    + fetch(client, label, cds_var, cds_model, experiment,
                            years[half:], dest, resolution))
        raise


def already_done(model_dir: Path, var: str, scenario: str) -> bool:
    d = model_dir / var
    return d.exists() and any(d.glob(f"*{scenario}*.nc"))


def unzip_into(zip_path: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith('.nc'):
                z.extract(name, dest)
                n += 1
    return n


# Candidate replacements to test with --probe (1-day requests, fast):
# Probe set: run with --discover BEFORE downloading. Daily uas/vas coverage on
# CDS is uneven across CMIP6 models - some publish only sfcWind at daily
# resolution - so confirm per model rather than assuming.
PROBE_MODELS = [
    # The five members already in the ensemble - probe these FIRST, since the
    # physics predictors have to exist for the members actually being used.
    'access_cm2', 'cnrm_cm6_1', 'mpi_esm1_2_lr', 'mri_esm2_0', 'noresm2_mm',
    'miroc6',             # candidate replacement for access_cm2
    # Candidate replacements, if a current member lacks daily wind:
    'ec_earth3',          # plain EC-Earth3 (mainland-SEA top pick family)
    'ec_earth3_veg_lr',   # low-res Veg variant (best in KH/LA/VN study)
    'ec_earth3_cc',       # carbon-cycle variant
]


# Variables the probe needs to resolve. The four targets are already on disk
# for the current members, and every extra combination is a REAL JOB in the
# CDS queue: the first probe submitted 8 x 10 x 3 = 240 of them, tripped the
# per-user queue limit, and every later request came back HTTP 400 - which is
# indistinguishable from "not held" unless the error text is read.
PROBE_VARIABLES = ('uas', 'vas', 'psl')


def probe(probe_vars=PROBE_VARIABLES, probe_exps=('ssp5_8_5',),
          probe_models=None, sleep_s: float = 2.0):
    """
    Small, throttled availability probe (see PROBE_VARIABLES).

    Clear pending jobs at https://cds.climate.copernicus.eu/requests before
    re-running, or the queue limit will reject everything again.
    """
    import time as _time
    import cdsapi
    c = cdsapi.Client(quiet=True)
    TMP_DIR.mkdir(exist_ok=True)
    print("Probing CDS holdings with 1-day requests "
          "(a few seconds per combination)...\n")
    results = {}
    errors = {}
    consecutive_fail = 0
    FAIL_FAST_AFTER = 6
    for m in (probe_models or PROBE_MODELS):
        for v in probe_vars:
            cdsv = VARIABLES[v]
            for exp, (tag, (y0, _)) in EXPERIMENTS.items():
                if probe_exps and exp not in probe_exps:
                    continue
                req = build_request(cdsv, m, exp, [y0])
                req['month'] = ['01']
                req['day'] = ['01']
                target = TMP_DIR / '_probe.zip'
                try:
                    c.retrieve('projections-cmip6', req, str(target))
                    target.unlink(missing_ok=True)
                    results[(m, v, tag)] = True
                    errors[(m, v, tag)] = ''
                    mark = 'OK  '
                    consecutive_fail = 0
                except Exception as e:
                    # Record WHY. A bare `except Exception: pass` here turned
                    # an authentication or licence failure into 240 identical
                    # '--' marks that read as "CDS does not hold this data",
                    # including for files already on disk.
                    results[(m, v, tag)] = False
                    msg = f"{type(e).__name__}: {e}"
                    errors[(m, v, tag)] = msg.replace('\n', ' ')[:800]
                    mark = '--  '
                    consecutive_fail += 1
                _time.sleep(sleep_s)
                print(f"  {mark} {m:18s} {v:7s} {tag}")
                if errors[(m, v, tag)]:
                    print(f"       {errors[(m, v, tag)]}")

                # Fail fast: if nothing at all succeeds early on, the problem
                # is the connection/credentials/licence, not the holdings.
                # Grinding through the rest wastes ten minutes and produces a
                # table that looks like a data finding but isn't.
                if consecutive_fail == FAIL_FAST_AFTER:
                    first = list(errors.values())[0]
                    if ('queued' in first.lower()
                            or 'rejected' in first.lower()):
                        print(f"\n!! CDS REJECTED THE JOBS - this is the "
                              f"per-user QUEUE LIMIT, not a holdings "
                              f"result.\n   {first}\n"
                              f"   Delete everything still queued at "
                              f"https://cds.climate.copernicus.eu/requests, "
                              f"wait a few minutes, then re-run.")
                        return 1
                    print(f"\n!! {FAIL_FAST_AFTER} consecutive failures with "
                          f"no success - this is not a holdings result.\n"
                          f"   First error:\n     "
                          f"{list(errors.values())[0]}\n"
                          f"   Check, in order:\n"
                          f"     1. ~/.cdsapirc exists and holds a CURRENT key "
                          f"(the CDS API moved to a new endpoint and key "
                          f"format; old keys silently 401)\n"
                          f"     2. the CMIP6 dataset licence is accepted on "
                          f"the dataset page while signed in\n"
                          f"     3. the machine can reach "
                          f"cds.climate.copernicus.eu\n"
                          f"   Re-run --probe once that is fixed.")
                    return 1
    # Report targets and physics predictors separately. A single
    # COMPLETE/partial verdict over all variables cannot distinguish "missing
    # one optional radiation field" from "missing the wind entirely", and the
    # wind is the one that decides whether orographic physics is possible.
    tags = [tag for _, (tag, _) in EXPERIMENTS.items()]

    def has(m, vs):
        return all(results.get((m, v, t), False) for v in vs for t in tags)

    probed = sorted({m for (m, _, _) in results})
    print("\nPer-model availability (probed: %s):" % ", ".join(tags))
    for m in probed:
        t = has(m, TARGET_VARIABLES)
        wind = has(m, ('uas', 'vas'))
        psl = has(m, ('psl',))
        if t and wind:
            verdict = "READY (targets + wind vector)"
        elif t and psl:
            verdict = "USABLE (targets + psl; geostrophic fallback)"
        elif t:
            verdict = "TARGETS ONLY (no orographic physics possible)"
        else:
            verdict = "INCOMPLETE TARGETS"
        probed_vars = sorted({v for (mm, v, _) in results if mm == m})
        missing = [v for v in probed_vars
                   if not all(results.get((m, v, t_), False)
                              for t_ in tags if (m, v, t_) in results)]
        print(f"  {verdict:46s} {m}")
        if missing:
            print(f"      missing: {', '.join(missing)}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('--model', choices=list(MODELS), help='only this model')
    p.add_argument('--variable', choices=list(VARIABLES),
                   help='only this variable')
    p.add_argument('--experiment', choices=list(EXPERIMENTS),
                   help='only this experiment')
    p.add_argument('--dry-run', action='store_true',
                   help='print the request list without downloading')
    p.add_argument('--probe-models', default='',
                   help='comma-separated models to probe (default: all '
                        'candidates). Use ONE model for a smoke test before '
                        'spending jobs on the full set.')
    p.add_argument('--probe-vars', default=','.join(PROBE_VARIABLES),
                   help='comma-separated variables to probe '
                        '(default: the ones that decide the design)')
    p.add_argument('--probe-exp', default='ssp5_8_5',
                   help="comma-separated experiments to probe, or 'all'. "
                        "Default ssp5_8_5 only: it is the hardest case, and "
                        "each combination costs a real CDS job against the "
                        "per-user queue limit.")
    p.add_argument('--probe', action='store_true',
                   help='test candidate models with tiny 1-day requests to '
                        'discover which model/variable/experiment '
                        'combinations actually exist on CDS')
    args = p.parse_args()

    if args.probe:
        pv = tuple(v.strip() for v in args.probe_vars.split(',') if v.strip())
        bad = [v for v in pv if v not in VARIABLES]
        if bad:
            print(f"unknown --probe-vars: {bad}; known: {sorted(VARIABLES)}")
            return 2
        pe = (() if args.probe_exp.strip().lower() == 'all'
              else tuple(e.strip() for e in args.probe_exp.split(',')
                         if e.strip()))
        bad = [e for e in pe if e not in EXPERIMENTS]
        if bad:
            print(f"unknown --probe-exp: {bad}; known: "
                  f"{sorted(EXPERIMENTS)} or 'all'")
            return 2
        pm = tuple(m.strip() for m in args.probe_models.split(',')
                   if m.strip()) or tuple(PROBE_MODELS)
        bad = [m for m in pm if m not in MODELS and m not in PROBE_MODELS]
        if bad:
            print(f"unknown --probe-models: {bad}")
            return 2
        n = len(pm) * len(pv) * (len(pe) or len(EXPERIMENTS))
        print(f"probing {len(pm)} models x {len(pv)} variables x "
              f"{len(pe) or len(EXPERIMENTS)} experiments = {n} CDS jobs\n")
        return probe(pv, pe, pm)

    models = {args.model: MODELS[args.model]} if args.model else MODELS
    variables = ({args.variable: VARIABLES[args.variable]}
                 if args.variable
                 else {v: VARIABLES[v] for v in DEFAULT_DOWNLOAD})
    experiments = ({args.experiment: EXPERIMENTS[args.experiment]}
                   if args.experiment else EXPERIMENTS)

    tasks = [(m, mdir, v, cdsv, exp, tag, list(range(y0, y1 + 1)),
              RESOLUTION.get(v, 'daily'))
             for m, mdir in models.items()
             for v, cdsv in variables.items()
             for exp, (tag, (y0, y1)) in experiments.items()]
    print(f"{len(tasks)} model x variable x experiment requests "
          f"(area N{AREA[0]} W{AREA[1]} S{AREA[2]} E{AREA[3]})\n")

    if args.dry_run:
        for m, mdir, v, cdsv, exp, tag, years, res in tasks:
            print(f"  {m:15s} {v:8s} {res:8s} {exp:11s} {years[0]}-{years[-1]}")
        return 0

    import cdsapi                       # deferred: dry-run needs no login
    c = cdsapi.Client()
    TMP_DIR.mkdir(exist_ok=True)
    ok, skipped, failed = [], [], []

    for m, mdir, v, cdsv, exp, tag, years, res in tasks:
        dest = OUT_ROOT / mdir / v          # e.g. inputs/cmip6/miroc6/uas_mon/
        label = f"{m}/{v}/{tag}"
        if already_done(OUT_ROOT / mdir, v, tag):
            print(f"SKIP  {label} (files already present)")
            skipped.append(label)
            continue

        print(f"GET   {label} ({years[0]}-{years[-1]}) ...")
        try:
            n = fetch(c, label, cdsv, m, exp, years, dest, res)
            print(f"OK    {label}: {n} file(s) -> {dest}")
            ok.append(label)
        except Exception as e:
            # Not every model/variable/experiment combination exists in
            # the CDS store (TaiESM1 daily is notably patchy) - record
            # and continue rather than aborting the whole batch.
            print(f"FAIL  {label}: {e}")
            failed.append((label, str(e)))

    print("\n" + "=" * 60)
    print(f"done: {len(ok)} downloaded, {len(skipped)} skipped, "
          f"{len(failed)} failed")
    if failed:
        print("\nFailed requests (combination may not exist on CDS; "
              "try ESGF for these):")
        for label, msg in failed:
            print(f"  {label}: {msg[:100]}")
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
