#!/usr/bin/env python3
"""Assemble MSAPE-ML-SP_run (the run-only package) from PIML/. Re-runnable: it rewrites the copied code, keeps
config/msape.env if the user already edited it. Python files are copied byte for byte except the path constants
listed in PATCHES (data locations read from environment variables, defaulting to the original paths)."""
import hashlib, json, re, shutil, sys
from pathlib import Path

DST = Path(__file__).resolve().parent.parent
ROOT = DST.parent
PIML = ROOT / "PIML"
CODE = json.loads(Path(sys.argv[1]).read_text())["need"] if len(sys.argv) > 1 else None
EXTRA = {"1_download/download_agera5_cds.py": ROOT / "obs_validation" / "download_agera5_cds.py"}
E = '__import__("os").environ.get'
D = f'{E}("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")'
R = f'{E}("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")'
I = f'{E}("MSAPE_INTERMEDIATE", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/intermediate")'
S = f'{E}("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))'
PATCHES = {
 "1_download/download_chirps.py": [('OUT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/chirps_2015-2023")',
     f'OUT = Path({E}("MSAPE_CHIRPS", "/Volumes/Output_new/MSAPE-ML-SP/inputs/chirps_2015-2023"))')],
 "1_download/download_cmip6_cds.py": [("OUT_ROOT = Path('/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6')", f'OUT_ROOT = Path({D}) / "inputs" / "cmip6"'),
     ("TMP_DIR = Path('/Volumes/Output_new/MSAPE-ML-SP/downloads_cds')", f'TMP_DIR = Path({D}) / "downloads_cds"')],
 "1_download/download_esgf_day.py": [('OUT_ROOT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6")', f'OUT_ROOT = Path({D}) / "inputs" / "cmip6"'),
     ('STAGE = Path("/Volumes/Output_new/MSAPE-ML-SP/downloads_esgf")', f'STAGE = Path({D}) / "downloads_esgf"')],
 "1_download/download_merra2.py": [('ROOT = Path("/Volumes/Output_new/MSAPE-ML-SP")', f'ROOT = Path({D})')],
 "1_download/download_orog.py": [('OUT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/orog")', f'OUT = Path({D}) / "inputs" / "orog"')],
 "1_download/download_agera5_cds.py": [("OUT_ROOT = Path('inputs/ag_era5')", f'OUT_ROOT = Path({D}) / "inputs" / "ag_era5"'),
     ("TMP_DIR = Path('downloads_cds')", f'TMP_DIR = Path({D}) / "downloads_cds"')],
 "2_preprocess/check_intermediates.py": [('DEF_INT = "/Volumes/Output_new/MSAPE-ML-SP/output_msape/intermediate"', f'DEF_INT = {I}'),
     ('DEF_RAW = "/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6"', f'DEF_RAW = {E}("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP") + "/inputs/cmip6"')],
 "3_inputs/build_driver_orog.py": [('NAT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6")', f'NAT = Path({D}) / "inputs" / "cmip6"'),
     ('ORO = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/orog")', f'ORO = Path({D}) / "inputs" / "orog"'),
     ('RAW_M2 = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/merra2_raw/merra2_hourly_1981.nc")', f'RAW_M2 = Path({D}) / "inputs" / "merra2_raw" / "merra2_hourly_1981.nc"')],
 "4_train/fit_raintail_qdm.py": [('RUNS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")', f'RUNS = Path({R})'),
     ('CACHE = Path.home() / "msape_stage" / "raindist_cache"', f'CACHE = Path({S}) / "raindist_cache"')],
 "4_train/fit_raintail_refq.py": [('RUNS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")', f'RUNS = Path({R})'),
     ('CACHE = Path.home() / "msape_stage" / "raindist_cache"', f'CACHE = Path({S}) / "raindist_cache"')],
 "4_train/refit_raindist.py": [('RUNS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")', f'RUNS = Path({R})'),
     ('OBS = Path.home() / "msape_stage" / "intermediate" / "obs_pr_regridded.nc"',
      f'OBS = Path({E}("MSAPE_INTERMEDIATE", str(Path.home() / "msape_stage" / "intermediate"))) / "obs_pr_regridded.nc"'),
     ('CACHE = Path.home() / "msape_stage" / "raindist_cache"', f'CACHE = Path({S}) / "raindist_cache"')],
 "6_apply/smooth_anchor.py": [('DS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs/downscaled")', f'DS = Path({R}) / "downscaled"')],
 "msapi.py": [('ROOT / "2_preprocess" / "namelist_preprocess_piml.yaml"', 'ROOT / "config" / "generated" / "namelist_preprocess_gcm.yaml"'),
     ('ROOT / "4_train" / "namelist_piml.yaml"),\n    "train"', 'ROOT / "config" / "generated" / "namelist_model.yaml"),\n    "train"'),
     ('ROOT / "4_train" / "train_piml.py",\n                   ROOT / "4_train" / "namelist_piml.yaml"', 'ROOT / "4_train" / "train_piml.py",\n                   ROOT / "config" / "generated" / "namelist_model.yaml"'),
     ('ROOT / "4_train" / "sweep.py",\n                   ROOT / "4_train" / "namelist_piml.yaml"),\n', ''),
     ('    "sweep":      (', ''),
     ('ROOT / "5_evaluate" / "evaluate_piml.py",\n                   ROOT / "4_train" / "namelist_piml.yaml"', 'ROOT / "5_evaluate" / "evaluate_piml.py",\n                   ROOT / "config" / "generated" / "namelist_model.yaml"')],
}
MSAPI_DOC = '''"""
MSAPE-ML-SP physics-core downscaler - entry point of the run-only package.

The stages are run by the scripts in run/ (see README.md); this entry point is what they call for the steps that
take a namelist:

    ./msape preprocess [--config config/generated/namelist_preprocess_gcm.yaml]
    ./msape inputs     [--config config/generated/namelist_model.yaml]
    ./msape train      [--config config/generated/namelist_model.yaml] [--arch physics] [--seed N]
    ./msape evaluate   [--config config/generated/namelist_model.yaml]
    ./msape test       [pytest args]

Library: piml/.
"""'''

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

changes, manifest = [], []
files = {rel: PIML / rel for rel in CODE if rel != "tests/test_attribution.py"}
files.update(EXTRA)
for t in sorted((PIML / "tests").glob("test_*.py")):
    if ".bak" not in t.name and t.name != "test_attribution.py":   # tests a paper-analysis script, not part of the run
        files[f"tests/{t.name}"] = t
for rel, src in sorted(files.items()):
    dst = DST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    txt = src.read_text()
    for old, new in PATCHES.get(rel, []):
        n = txt.count(old)
        if n != 1:
            raise SystemExit(f"{rel}: patch target found {n} times: {old[:70]}")
        txt = txt.replace(old, new)
        changes.append((rel, old, new))
    if rel == "msapi.py":
        i = txt.index('"""'); j = txt.index('"""', i + 3) + 3
        txt = txt[:i] + MSAPI_DOC + txt[j:]
        assert '"sweep"' not in txt and "namelist_piml" not in txt, "msapi defaults"
    dst.write_text(txt)
    shutil.copymode(src, dst)
    manifest.append((rel, str(src.relative_to(ROOT)), sha(src), sha(dst)))
# files from an earlier assembly that are no longer part of the package: moved aside (deleting is not allowed here)
for sub in ("1_download", "2_preprocess", "3_inputs", "4_train", "5_evaluate", "6_apply", "piml", "tests"):
    for q in sorted((DST / sub).rglob("*")) if (DST / sub).exists() else []:
        rel = q.relative_to(DST).as_posix()
        if q.is_file() and rel not in files:
            t = ROOT / "_to_delete" / "MSAPE-ML-SP_run" / rel
            t.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(q), str(t)); print("moved aside:", rel)
shutil.copy2(PIML / "msape", DST / "msape")
lines = ["# File provenance: package path, source path, sha256 of the source, sha256 of the copy (equal unless patched)"]
lines += [f"{a}\t{b}\t{c}\t{d}{'' if c == d else '  PATCHED (see CHANGES.md)'}" for a, b, c, d in manifest]
(DST / "PROVENANCE.tsv").write_text("\n".join(lines) + "\n")
md = ["# Changes against PIML/", "",
      "Every Python file is a copy of the file in PIML/ that the paper's runs used. The only edits are the path constants",
      "below, which now read an environment variable (set by config/msape.env) and fall back to the original path, and the",
      "default namelists and help text of msapi.py. No computation is changed.", ""]
for rel, old, new in changes:
    md += [f"- `{rel}`", f"  - was: `{old.strip()}`", f"  - now: `{new.strip()}`"]
md += ["- `msapi.py`: help text rewritten for this package; the `sweep` command (development ablations) removed."]
(DST / "CHANGES.md").write_text("\n".join(md) + "\n")
print(f"copied {len(files)} files, {len(changes)} path edits; PROVENANCE.tsv, CHANGES.md written")
