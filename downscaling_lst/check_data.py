"""
check_data.py
-------------
Pre-flight data inspection tool for LST Downscaling v1.

Run this BEFORE run.py to verify that:
  - Files are discovered correctly from your folder / pattern / date-format combination
  - Images have the expected spatial dimensions and CRS
  - LST values fall within the expected physical range
  - Common calibration dates exist between Landsat and MODIS

Usage
-----
  python check_data.py                   # inspect all sites defined in run.py
  python check_data.py --sites site1     # inspect a single site
  python check_data.py --n-preview 5     # show stats for first 5 images per sensor
"""



import argparse

import os

import sys



import numpy as np

import rasterio

from rasterio.warp import calculate_default_transform



from downscaling_lst_v1 import (

    Config,

    discover_files,

    _read_reference_meta,

    _resample_to_reference,

    _make_mask,

    _julian_to_datetime,

)





try:

    from run import SITES, SHARED_PARAMS

except ImportError:

    print("ERROR: could not import SITES from run.py.  "

          "Make sure run.py is in the same folder.")

    sys.exit(1)













def _hr(char="", width=60):

    print(char * width)





def _section(title: str):

    _hr("")

    print(f"  {title}")

    _hr("")





def _subsection(title: str):

    print(f"\n   {title}")





def _inspect_image(filepath: str, lst_min: float, lst_max: float) -> dict:

    """
    Read one GeoTIFF and return a summary dict with shape, CRS, value range,
    and percentage of valid (clear-sky) pixels.
    """

    with rasterio.open(filepath) as src:

        arr  = src.read(1).astype(np.float32)

        meta = src.meta

        res  = src.res



    mask   = np.isfinite(arr) & (arr >= lst_min) & (arr <= lst_max)

    pct    = float(mask.mean()) * 100

    valid  = arr[mask]



    return dict(

        height  = meta["height"],

        width   = meta["width"],

        crs     = str(meta["crs"]),

        res_m   = res,

        val_min = float(valid.min()) if valid.size > 0 else float("nan"),

        val_max = float(valid.max()) if valid.size > 0 else float("nan"),

        val_mean= float(valid.mean()) if valid.size > 0 else float("nan"),

        pct_valid = pct,

        n_pixels  = mask.sum(),

    )













def check_site(site_def: dict, n_preview: int, lst_min: float, lst_max: float) -> bool:

    """
    Inspect one site.  Returns True if everything looks OK, False otherwise.
    """

    name = site_def["name"]

    _section(f"Site: {name}")

    ok = True





    _subsection("File discovery")



    try:

        landsat_files = discover_files(

            site_def["landsat_dir"],

            site_def["landsat_pattern"],

            site_def["landsat_date_fmt"],

        )

    except NotADirectoryError as e:

        print(f"    ERROR: {e}")

        return False



    try:

        modis_files = discover_files(

            site_def["modis_dir"],

            site_def["modis_pattern"],

            site_def["modis_date_fmt"],

        )

    except NotADirectoryError as e:

        print(f"    ERROR: {e}")

        return False



    n_l = len(landsat_files)

    n_m = len(modis_files)

    print(f"    Landsat : {n_l} files found in {site_def['landsat_dir']!r}")

    print(f"    MODIS   : {n_m} files found in {site_def['modis_dir']!r}")



    if n_l == 0:

        print("    ERROR: No Landsat files found.  Check directory and pattern.")

        ok = False

    if n_m == 0:

        print("    ERROR: No MODIS files found.  Check directory and pattern.")

        ok = False

    if not ok:

        return False





    l_sorted = sorted(landsat_files.keys())

    m_sorted = sorted(modis_files.keys())

    print(f"    Landsat date range: "

          f"{_julian_to_datetime(l_sorted[0]).date()}  →  "

          f"{_julian_to_datetime(l_sorted[-1]).date()}")

    print(f"    MODIS   date range: "

          f"{_julian_to_datetime(m_sorted[0]).date()}  →  "

          f"{_julian_to_datetime(m_sorted[-1]).date()}")





    common = sorted(set(l_sorted) & set(m_sorted))

    print(f"    Common (calib) dates: {len(common)}", end="")

    if common:

        sample = [_julian_to_datetime(d).strftime("%Y-%m-%d") for d in common[:5]]

        print(f"  →  {sample}" + (" ..." if len(common) > 5 else ""))

    else:

        print()

        print("    WARNING: No common dates — harmonization will not work.")

        ok = False





    _subsection("Reference grid (first Landsat image)")

    ref_path = landsat_files[l_sorted[0]]

    ref_meta = _read_reference_meta(ref_path)

    print(f"    File   : {os.path.basename(ref_path)}")

    print(f"    Size   : {ref_meta['width']} × {ref_meta['height']} px")

    print(f"    CRS    : {ref_meta['crs']}")

    with rasterio.open(ref_path) as src:

        res = src.res

        print(f"    Pixel  : {res[0]:.2f} × {res[1]:.2f} (CRS units)")





    _subsection(f"Landsat image stats (first {min(n_preview, n_l)})")

    print(f"    {'Date':<12}  {'H×W':>12}  {'Min K':>7}  {'Max K':>7}  "

          f"{'Mean K':>8}  {'Clear%':>7}  {'ValidPx':>9}")

    print(f"    {'-'*12}  {'-'*12}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*7}  {'-'*9}")



    for d in l_sorted[:n_preview]:

        s = _inspect_image(landsat_files[d], lst_min, lst_max)

        date_str = _julian_to_datetime(d).strftime("%Y-%m-%d")

        hw = f"{s['height']}×{s['width']}"

        print(

            f"    {date_str:<12}  {hw:>12}  "

            f"{s['val_min']:>7.2f}  {s['val_max']:>7.2f}  "

            f"{s['val_mean']:>8.2f}  {s['pct_valid']:>6.1f}%  "

            f"{s['n_pixels']:>9,}"

        )

        if s["pct_valid"] < 10:

            print(f"      WARNING: less than 10% valid pixels on {date_str}")



    _subsection(f"MODIS image stats after resampling (first {min(n_preview, n_m)})")

    print(f"    {'Date':<12}  {'Min K':>7}  {'Max K':>7}  "

          f"{'Mean K':>8}  {'Clear%':>7}  {'ValidPx':>9}")

    print(f"    {'-'*12}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*7}  {'-'*9}")



    for d in m_sorted[:n_preview]:



        arr = _resample_to_reference(modis_files[d], ref_meta)

        mask  = _make_mask(arr, lst_min, lst_max)

        valid = arr[0][mask]

        pct   = float(mask.mean()) * 100

        date_str = _julian_to_datetime(d).strftime("%Y-%m-%d")

        v_min = float(valid.min())  if valid.size > 0 else float("nan")

        v_max = float(valid.max())  if valid.size > 0 else float("nan")

        v_mean= float(valid.mean()) if valid.size > 0 else float("nan")

        print(

            f"    {date_str:<12}  "

            f"{v_min:>7.2f}  {v_max:>7.2f}  "

            f"{v_mean:>8.2f}  {pct:>6.1f}%  "

            f"{mask.sum():>9,}"

        )





    _subsection("Alignment / overlap check")

    if common:

        d     = common[0]

        ls_s  = _inspect_image(landsat_files[d], lst_min, lst_max)

        md_arr = _resample_to_reference(modis_files[d], ref_meta)

        md_mask = _make_mask(md_arr, lst_min, lst_max)

        md_valid = md_arr[0][md_mask]

        md_mean  = float(md_valid.mean()) if md_valid.size > 0 else float("nan")

        date_str = _julian_to_datetime(d).strftime("%Y-%m-%d")

        ratio = ls_s["val_mean"] / (md_mean + 1e-6)

        print(f"    On common date {date_str}:")

        print(f"      Landsat mean LST : {ls_s['val_mean']:.2f} K")

        print(f"      MODIS   mean LST : {md_mean:.2f} K")

        print(f"      LS/MODIS ratio   : {ratio:.4f}  (expected ~1.0)")

        if not (0.90 < ratio < 1.10):

            print("      WARNING: ratio is far from 1.0 — check units "

                  "(both should be in Kelvin).")

            ok = False

        else:

            print("      Ratio looks reasonable.")





    _subsection("Output folder")

    out_dir = site_def.get("output_dir", "data/output/")

    if os.path.isdir(out_dir):

        already = [f for f in os.listdir(out_dir) if f.endswith(".tif")]

        print(f"    {out_dir!r}  →  {len(already)} .tif files already present")

    else:

        print(f"    {out_dir!r}  →  will be created on first run")



    print(f"\n  Site {name}: {'OK' if ok else 'ISSUES FOUND (see warnings above)'}")

    return ok













def main():

    parser = argparse.ArgumentParser(

        description="Pre-flight data check for LST Downscaling v1.",

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    parser.add_argument(

        "--sites", nargs="*", default=None, metavar="SITE_NAME",

        help="Names of sites to inspect. Omit to check all sites.",

    )

    parser.add_argument(

        "--n-preview", type=int, default=3, metavar="N",

        help="Number of images to show stats for per sensor.",

    )

    parser.add_argument("--lst-min", type=float, default=250.0)

    parser.add_argument("--lst-max", type=float, default=340.0)

    args = parser.parse_args()



    sites_to_check = args.sites or []

    results = {}



    for site_def in SITES:

        name = site_def["name"]

        if sites_to_check and name not in sites_to_check:

            continue

        ok = check_site(site_def, args.n_preview, args.lst_min, args.lst_max)

        results[name] = ok





    _section("Overall Summary")

    all_ok = True

    for name, ok in results.items():

        marker = "" if ok else ""

        print(f"  {marker}  {name}")

        if not ok:

            all_ok = False



    if all_ok:

        print("\n  All sites look good.  You can now run:  python run.py")

    else:

        print("\n  Fix the issues above before running the pipeline.")





if __name__ == "__main__":

    main()

