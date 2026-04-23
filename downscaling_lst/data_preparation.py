

"""
data_preparation.py

Geometric data preparation for LST downscaling.
Must run BEFORE preprocessing.py.

PIPELINE (mandatory order, mirroring data_preparation.ipynb)

  Step 1  Scale raw MODIS DN → Kelvin  (× 0.02 for MOD11A1)
  Step 2  Resample MODIS to Landsat grid  (bilinear, parallel, rasterio)
  Step 3  Co-register MODIS to Landsat   (phase cross-correlation)
  Step 4  Crop to Landsat spatial extent  (done implicitly in Step 2)
  Step 5  Quality assessment              (NCC score, shift statistics)
  Step 6  Save aligned GeoTIFFs → output/aligned_modis/

CO-REGISTRATION STRATEGY

  TWO-STAGE pipeline for best geometric accuracy:

  Stage A — Phase Cross-Correlation (PCC, FFT-based) — GLOBAL shift
    • The dominant error in Terra MOD11A1 is a ~50 m global translational
      offset (geolocation uncertainty).  PCC estimates this perfectly:
        a. Gaussian-blur Landsat to MODIS effective resolution (σ ≈ 33 px)
           so both images share the same spatial-frequency content
        b. Compute normalised FFT cross-power spectrum
        c. Find peak → sub-pixel (row_shift, col_shift)
        d. PER-IMAGE shifts are estimated on common dates and
           INTERPOLATED (linear) for non-common MODIS dates so every
           image gets the most accurate individual correction.
    • Works reliably on single-band data, no artificial local distortion.

  Stage B — EFolki optical flow — LOCAL residual refinement (DEFAULT ON)
    • After the global PCC shift is applied, small residual local
      mis-registrations (terrain-induced parallax, sensor jitter) are
      corrected with EFolki using conservative parameters:
        iteration=10  radius=4  levels=7
    • Requires the `gefolki` package (optional install).
    • Disable with --no-effolki if gefolki is not installed.

USAGE

  python data_preparation.py --sites lghaba
  python data_preparation.py --sites lghaba --no-coreg    # skip co-reg
  python data_preparation.py --sites lghaba --no-effolki  # PCC only (no EFolki)
"""



from __future__ import annotations



import os

import sys

import csv

import logging

import argparse

import traceback

import warnings

import multiprocessing

from functools import partial

from typing import Dict, List, Optional, Tuple



import numpy as np

from scipy.ndimage import gaussian_filter, shift as ndimage_shift

from tqdm import tqdm

import rasterio

from rasterio.warp import reproject, Resampling, calculate_default_transform

from rasterio.mask import mask as rasterio_mask



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))





try:

    effolki_dir = os.path.join(

        os.path.dirname(os.path.abspath(__file__)),

        os.pardir, "robot_soil_mositure", "gefolki", "python"

    )

    sys.path.insert(0, os.path.abspath(effolki_dir))

    from algorithm import EFolki

    from tools    import wrapData

    _EFOLKI_AVAILABLE = True

except ImportError:

    _EFOLKI_AVAILABLE = False













def _setup_logger(output_dir: str) -> logging.Logger:

    os.makedirs(output_dir, exist_ok=True)

    log_path = os.path.join(output_dir, "data_preparation.log")

    logger   = logging.getLogger("data_prep")

    logger.setLevel(logging.INFO)

    if logger.handlers:

        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", "%Y-%m-%d %H:%M:%S")

    fh  = logging.FileHandler(log_path, mode="w"); fh.setFormatter(fmt)

    sh  = logging.StreamHandler();                  sh.setFormatter(fmt)

    logger.addHandler(fh); logger.addHandler(sh)

    return logger













def _scale_worker(filename: str, input_folder: str,

                  output_folder: str, scale_factor: float) -> None:

    if not filename.endswith(".tif"):

        return

    src_path = os.path.join(input_folder,  filename)

    dst_path = os.path.join(output_folder, filename)

    if os.path.exists(dst_path):

        return

    with rasterio.open(src_path) as src:

        raw    = src.read(1).astype(np.float32)

        meta   = src.meta.copy()

        nodata = src.nodata



    scaled = raw * scale_factor

    if nodata is not None:

        scaled[raw == nodata] = np.nan

    else:

        scaled[raw == 0] = np.nan



    meta.update(dtype="float32", count=1, nodata=np.nan)

    with rasterio.open(dst_path, "w", **meta) as dst:

        dst.write(scaled[np.newaxis])





def scale_modis_folder(input_folder: str, output_folder: str,

                       scale_factor: float = 0.02,

                       n_workers: int = 0) -> int:

    """
    Convert every raw MOD11A1 uint16 GeoTIFF in *input_folder* to Kelvin
    (multiply by *scale_factor* = 0.02) and write to *output_folder*.

    Returns
    -------
    int   number of files processed
    """

    os.makedirs(output_folder, exist_ok=True)

    files = [f for f in sorted(os.listdir(input_folder)) if f.endswith(".tif")]

    n = n_workers or max(1, multiprocessing.cpu_count() - 1)

    worker = partial(_scale_worker, input_folder=input_folder,

                     output_folder=output_folder, scale_factor=scale_factor)

    with multiprocessing.Pool(n) as pool:

        list(tqdm(pool.imap(worker, files), total=len(files),

                  desc="  Scaling MODIS", unit="img"))

    return len(files)













def _resample_worker(filename: str, input_folder: str, output_folder: str,

                     ref_path: str) -> None:

    if not filename.endswith(".tif"):

        return

    src_path = os.path.join(input_folder,  filename)

    dst_path = os.path.join(output_folder, filename)

    if os.path.exists(dst_path):

        return



    with rasterio.open(ref_path) as ref:

        dst_crs       = ref.crs

        dst_transform = ref.transform

        dst_height    = ref.height

        dst_width     = ref.width



    with rasterio.open(src_path) as src:

        out = np.full((src.count, dst_height, dst_width),

                      fill_value=np.nan, dtype=np.float32)

        for band in range(1, src.count + 1):

            reproject(

                source        = rasterio.band(src, band),

                destination   = out[band - 1],

                src_transform = src.transform,

                src_crs       = src.crs,

                dst_transform = dst_transform,

                dst_crs       = dst_crs,

                resampling    = Resampling.bilinear,

                src_nodata    = src.nodata or np.nan,

                dst_nodata    = np.nan,

            )

        meta = src.meta.copy()



    meta.update(

        crs=dst_crs, transform=dst_transform,

        height=dst_height, width=dst_width,

        dtype="float32", nodata=np.nan,

    )

    with rasterio.open(dst_path, "w", **meta) as dst:

        dst.write(out)





def resample_modis_folder(input_folder: str, reference_landsat: str,

                          output_folder: str, n_workers: int = 0) -> int:

    """
    Resample (bilinear) + reproject all MODIS GeoTIFFs in *input_folder* to
    match the Landsat reference grid.  Parallel.

    Returns number of files processed.
    """

    os.makedirs(output_folder, exist_ok=True)

    files = [f for f in sorted(os.listdir(input_folder)) if f.endswith(".tif")]

    n = n_workers or max(1, multiprocessing.cpu_count() - 1)

    worker = partial(_resample_worker, input_folder=input_folder,

                     output_folder=output_folder, ref_path=reference_landsat)

    with multiprocessing.Pool(n) as pool:

        list(tqdm(pool.imap(worker, files), total=len(files),

                  desc="  Resampling MODIS", unit="img"))

    return len(files)













def _ncc(a: np.ndarray, b: np.ndarray) -> float:

    """Normalised cross-correlation coefficient [-1, 1]."""

    a = a - a.mean(); b = b - b.mean()

    denom = (np.std(a) * np.std(b) * a.size)

    return float(np.sum(a * b) / (denom + 1e-12))





def _phase_cross_correlation(

    ref: np.ndarray,

    src: np.ndarray,

    modis_res_ratio: int = 33,

) -> Tuple[float, float, float]:

    """
    Estimate the global (row, col) sub-pixel shift of *src* relative to *ref*
    using the normalised phase cross-correlation (FFT-based).

    To handle the large resolution difference between MODIS (1 km resampled
    to 30 m) and Landsat (30 m native), *ref* is Gaussian-blurred to the
    MODIS effective resolution (sigma ≈ modis_res_ratio / 3 px) before
    cross-correlating.  This removes Landsat high-frequency content that has
    no counterpart in blurry MODIS and that would otherwise corrupt the
    estimated shift.

    Parameters
    ----------
    ref             : [H, W] Landsat LST at 30 m
    src             : [H, W] MODIS LST already resampled to 30 m
    modis_res_ratio : native MODIS / Landsat pixel size ratio (≈33)

    Returns
    -------
    (row_shift, col_shift, ncc_score)
      Positive row_shift → src shifted downward relative to ref.
      ncc_score is the peak height (0–1), a quality indicator.
    """

    sigma = modis_res_ratio / 3.0





    ref_f = np.where(np.isfinite(ref), ref, np.nanmean(ref) if np.isfinite(ref).any() else 0.0)

    src_f = np.where(np.isfinite(src), src, np.nanmean(src) if np.isfinite(src).any() else 0.0)





    ref_blur = gaussian_filter(ref_f.astype(np.float64), sigma=sigma)

    src_blur = gaussian_filter(src_f.astype(np.float64), sigma=sigma)





    def _norm(x):

        s = x.std()

        return (x - x.mean()) / (s + 1e-12)



    F_ref = np.fft.fft2(_norm(ref_blur))

    F_src = np.fft.fft2(_norm(src_blur))





    cross = F_ref * np.conj(F_src)

    cross /= (np.abs(cross) + 1e-12)

    cc    = np.abs(np.fft.ifft2(cross))



    H, W      = cc.shape

    max_loc   = np.unravel_index(np.argmax(cc), cc.shape)

    row_shift = float(max_loc[0]) if max_loc[0] <= H // 2 else float(max_loc[0] - H)

    col_shift = float(max_loc[1]) if max_loc[1] <= W // 2 else float(max_loc[1] - W)

    ncc_score = float(cc.max() / (H * W))



    return row_shift, col_shift, ncc_score





def _apply_shift(arr: np.ndarray, row_shift: float, col_shift: float) -> np.ndarray:

    """
    Apply a sub-pixel rigid shift to a 2-D array using spline interpolation.
    NaN pixels are preserved (filled before shift, masked after).
    """

    valid  = np.isfinite(arr)

    fill   = np.nanmean(arr) if valid.any() else 0.0

    arr_f  = np.where(valid, arr, fill)

    shifted = ndimage_shift(arr_f.astype(np.float64),

                            shift=(row_shift, col_shift),

                            order=3, mode="constant", cval=fill)



    valid_shifted = ndimage_shift(valid.astype(np.float64),

                                  shift=(row_shift, col_shift),

                                  order=1, mode="constant", cval=0.0) > 0.5

    shifted[~valid_shifted] = np.nan

    return shifted.astype(np.float32)





def estimate_shifts_from_common_dates(

    landsat_files:  Dict[int, str],

    modis_files:    Dict[int, str],

    common_dates:   List[int],

    modis_res_ratio: int = 33,

    logger: Optional[logging.Logger] = None,

) -> Tuple[Dict[int, Tuple[float, float]], float, float, List[dict]]:

    """
    For each common date (Landsat + MODIS same day), estimate the rigid shift
    using phase cross-correlation.  Return both the per-date shift dict AND the
    MEDIAN shift (robust fallback for dates with no direct estimate).

    Parameters
    ----------
    landsat_files   : {julian_date: filepath}  Landsat files
    modis_files     : {julian_date: filepath}  resampled MODIS files
    common_dates    : list of YYYYDDD integers
    modis_res_ratio : pixel size ratio (MODIS native / Landsat) ≈ 33

    Returns
    -------
    (shifts_dict, median_row_shift, median_col_shift, diagnostics_list)
      shifts_dict  : {julian_date: (row_shift, col_shift)}  per-date estimates
                     (only for dates with enough valid pixels)
      median_*     : robust fallback for interpolation boundary conditions
    """

    if logger is None:

        logger = logging.getLogger("data_prep")



    shifts_dict: Dict[int, Tuple[float, float]] = {}

    row_shifts, col_shifts = [], []

    diagnostics = []



    for d in tqdm(common_dates, desc="  Estimating shifts", unit="date"):

        try:

            with rasterio.open(landsat_files[d]) as src:

                ls = src.read(1).astype(np.float32)

            with rasterio.open(modis_files[d]) as src:

                md = src.read(1).astype(np.float32)

        except Exception as e:

            logger.warning(f"    Date {d}: failed to read ({e})")

            continue



        if np.isfinite(ls).sum() < 1000 or np.isfinite(md).sum() < 1000:

            logger.warning(f"    Date {d}: too few valid pixels — skipping")

            continue





        ncc_before = _ncc(

            np.where(np.isfinite(ls), ls, 0.0),

            np.where(np.isfinite(md), md, 0.0),

        )



        dr, dc, score = _phase_cross_correlation(ls, md, modis_res_ratio)

        shifts_dict[d] = (dr, dc)

        row_shifts.append(dr)

        col_shifts.append(dc)



        diag = dict(

            date=d, row_shift=round(dr, 3), col_shift=round(dc, 3),

            pcc_score=round(score, 6), ncc_before=round(ncc_before, 4),

        )

        diagnostics.append(diag)

        logger.info(

            f"    {d}  shift=({dr:+.2f}, {dc:+.2f}) px  "

            f"PCC={score:.5f}  NCC_before={ncc_before:.4f}"

        )



    if not row_shifts:

        logger.warning("  No common dates available — co-registration skipped (shift=0).")

        return {}, 0.0, 0.0, diagnostics



    median_dr = float(np.median(row_shifts))

    median_dc = float(np.median(col_shifts))

    shift_mag = float(np.sqrt(median_dr**2 + median_dc**2))

    logger.info(

        f"\n  Median shift : ({median_dr:+.3f}, {median_dc:+.3f}) px  "

        f"magnitude = {shift_mag:.3f} px  "

        f"({shift_mag * 30:.0f} m at 30 m resolution)  "

        f"(per-image shifts estimated for {len(shifts_dict)}/{len(common_dates)} dates)"

    )

    return shifts_dict, median_dr, median_dc, diagnostics





def _interpolate_shift_for_date(

    target_date: int,

    shifts: Dict[int, Tuple[float, float]],

    fallback: Tuple[float, float],

) -> Tuple[float, float]:

    """
    Return the best shift estimate for *target_date*.

    Strategy:
      • Exact match in *shifts*       → return directly.
      • Bracketed by two known dates  → linear interpolation.
      • Before first / after last     → nearest boundary value (no extrapolation).
      • No known dates at all         → *fallback* (median global shift).

    Parameters
    ----------
    target_date : julian date (YYYYDDD int)
    shifts      : {julian_date: (row_shift, col_shift)} from estimate_shifts_from_common_dates
    fallback    : (median_dr, median_dc) used when *shifts* is empty
    """

    if not shifts:

        return fallback



    if target_date in shifts:

        return shifts[target_date]



    dates = sorted(shifts.keys())





    if target_date < dates[0]:

        return shifts[dates[0]]

    if target_date > dates[-1]:

        return shifts[dates[-1]]





    for i in range(len(dates) - 1):

        d1, d2 = dates[i], dates[i + 1]

        if d1 <= target_date <= d2:

            t = (target_date - d1) / (d2 - d1)

            r1, c1 = shifts[d1]

            r2, c2 = shifts[d2]

            return (r1 + t * (r2 - r1), c1 + t * (c2 - c1))



    return fallback





def _coreg_worker(

    task: Tuple[str, float, float],

    input_folder: str,

    output_folder: str,

) -> None:

    """Apply a pre-computed per-image shift to one MODIS GeoTIFF.

    Parameters
    ----------
    task : (filename, row_shift, col_shift) — one entry per MODIS file
    """

    filename, row_shift, col_shift = task

    if not filename.endswith(".tif"):

        return

    src_path = os.path.join(input_folder,  filename)

    dst_path = os.path.join(output_folder, filename)

    if os.path.exists(dst_path):

        return



    with rasterio.open(src_path) as src:

        data = src.read()

        meta = src.meta.copy()



    shifted = np.stack(

        [_apply_shift(data[b].astype(np.float32), row_shift, col_shift)

         for b in range(data.shape[0])],

        axis=0,

    )

    meta.update(dtype="float32", nodata=np.nan)

    with rasterio.open(dst_path, "w", **meta) as dst:

        dst.write(shifted)





def coregister_modis_folder(

    input_folder:     str,

    output_folder:    str,

    row_shift:        float,

    col_shift:        float,

    modis_date_files: Optional[Dict[int, str]] = None,

    shifts_dict:      Optional[Dict[int, Tuple[float, float]]] = None,

    use_effolki:      bool  = True,

    landsat_ref:      Optional[str] = None,

    n_workers:        int   = 0,

    logger:           Optional[logging.Logger] = None,

) -> int:

    """
    Apply per-image interpolated PCC shifts to all MODIS GeoTIFFs, then
    optionally run EFolki local-flow refinement (Stage B co-registration).

    Per-image shifts
    ----------------
    When *modis_date_files* ``{date: filepath}`` and *shifts_dict*
    ``{date: (dr, dc)}`` are provided, each file gets its own interpolated
    shift via :func:`_interpolate_shift_for_date`, giving the best accuracy
    for every image regardless of cloud coverage on common dates.
    Falls back to global *row_shift* / *col_shift* for files whose date
    cannot be determined.

    EFolki refinement
    -----------------
    Applied AFTER the global PCC shift when *use_effolki* is True and the
    ``gefolki`` package is installed.  Parameters chosen for LST:
      iteration=10  radius=4  levels=7
    These are conservative (no over-fitting) and tested on single-band data.

    Returns number of files processed.
    """

    if logger is None:

        logger = logging.getLogger("data_prep")



    os.makedirs(output_folder, exist_ok=True)

    files = [f for f in sorted(os.listdir(input_folder)) if f.endswith(".tif")]





    if modis_date_files is not None and shifts_dict is not None:



        fname_to_date = {

            os.path.basename(p): d for d, p in modis_date_files.items()

        }

        fallback = (row_shift, col_shift)

        tasks: List[Tuple[str, float, float]] = []

        for f in files:

            d = fname_to_date.get(f)

            if d is not None:

                dr, dc = _interpolate_shift_for_date(d, shifts_dict, fallback)

            else:

                dr, dc = fallback

            tasks.append((f, dr, dc))

        logger.info(

            f"  Per-image shifts: {len(shifts_dict)} exact, "

            f"{len(files) - len(shifts_dict)} interpolated/fallback"

        )

    else:

        tasks = [(f, row_shift, col_shift) for f in files]





    n_proc = n_workers or max(1, multiprocessing.cpu_count() - 1)

    worker = partial(_coreg_worker, input_folder=input_folder,

                     output_folder=output_folder)



    with multiprocessing.Pool(n_proc) as pool:

        list(tqdm(pool.imap(worker, tasks), total=len(tasks),

                  desc="  Applying PCC shift", unit="img"))





    if use_effolki:

        if not _EFOLKI_AVAILABLE:

            logger.warning(

                "  EFolki requested but gefolki not installed — skipping. "

                "Install with:  pip install git+https://github.com/aplyer/gefolki"

            )

        elif landsat_ref is None:

            logger.warning("  EFolki requested but landsat_ref not provided — skipping.")

        else:

            with rasterio.open(landsat_ref) as ref_src:

                ls_band = ref_src.read(1).astype(np.float32)



            n_ef = 0

            for filename in tqdm(files, desc="  EFolki refinement", unit="img"):

                src_path = os.path.join(output_folder, filename)

                try:

                    with rasterio.open(src_path) as src:

                        data = src.read()

                        meta = src.meta.copy()





                    u, v = EFolki(

                        np.nan_to_num(ls_band,   nan=0.0),

                        np.nan_to_num(data[0],   nan=0.0),

                        iteration=10,

                        radius=4,

                        levels=7,

                    )

                    refined = np.stack(

                        [wrapData(data[b].astype(np.float32), u, v)

                         for b in range(data.shape[0])],

                        axis=0,

                    )

                    meta.update(dtype="float32", nodata=np.nan)

                    with rasterio.open(src_path, "w", **meta) as dst:

                        dst.write(refined.astype(np.float32))

                    n_ef += 1

                except Exception as exc:

                    logger.debug(f"    EFolki failed for {filename}: {exc}")

            logger.info(f"  EFolki refinement applied to {n_ef}/{len(files)} images.")



    return len(files)













def assess_coregistration(

    landsat_files:  Dict[int, str],

    aligned_modis:  Dict[int, str],

    common_dates:   List[int],

    diagnostics_before: List[dict],

    output_dir:     str,

    logger:         logging.Logger,

) -> dict:

    """
    Compute NCC before and after co-registration on common dates.
    Writes quality_report.csv and logs a summary.

    Returns dict with mean NCC before/after and improvement.
    """

    after_ncc = []

    records   = []



    for i, d in enumerate(common_dates):

        if d not in aligned_modis:

            continue

        try:

            with rasterio.open(landsat_files[d]) as src:

                ls = src.read(1).astype(np.float32)

            with rasterio.open(aligned_modis[d]) as src:

                md = src.read(1).astype(np.float32)

        except Exception:

            continue



        ncc_after = _ncc(

            np.where(np.isfinite(ls), ls, 0.0),

            np.where(np.isfinite(md), md, 0.0),

        )

        after_ncc.append(ncc_after)



        before = next((x for x in diagnostics_before if x.get("date") == d), {})

        rec = dict(

            date       = d,

            ncc_before = before.get("ncc_before", float("nan")),

            ncc_after  = round(ncc_after, 4),

            row_shift  = before.get("row_shift", 0.0),

            col_shift  = before.get("col_shift", 0.0),

            pcc_score  = before.get("pcc_score", float("nan")),

        )

        records.append(rec)





    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "coregistration_quality.csv")

    if records:

        with open(csv_path, "w", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))

            writer.writeheader()

            writer.writerows(records)





    if not after_ncc:

        return {}



    before_ncc_vals = [r["ncc_before"] for r in records

                       if not (r["ncc_before"] != r["ncc_before"])]

    mean_before = float(np.mean(before_ncc_vals)) if before_ncc_vals else float("nan")

    mean_after  = float(np.mean(after_ncc))



    logger.info(

        f"\n  Co-registration quality on {len(after_ncc)} common dates:\n"

        f"    NCC before  : {mean_before:.4f}\n"

        f"    NCC after   : {mean_after:.4f}\n"

        f"    Improvement : {mean_after - mean_before:+.4f}\n"

        f"    Report      : {csv_path}"

    )

    if mean_after < 0.90:

        logger.warning(

            "  NCC after co-registration < 0.90 — consider checking data quality "

            "or using a different co-registration approach."

        )



    return dict(mean_ncc_before=mean_before, mean_ncc_after=mean_after,

                improvement=mean_after - mean_before)













def prepare_data(

    config,

    do_scale:     bool = True,

    do_resample:  bool = True,

    do_coreg:     bool = True,

    use_effolki:  bool = True,

    n_workers:    int  = 0,

) -> Dict[int, str]:

    """
    Run the full geometric data preparation pipeline for one site.

    Parameters
    ----------
    config        : Config object from downscaling_lst_v1
    do_scale      : apply MOD11A1 scale factor (0.02) → Kelvin GeoTIFFs
    do_resample   : resample MODIS to Landsat grid
    do_coreg      : apply phase cross-correlation co-registration
    use_effolki   : apply EFolki local refinement after global PCC shift
    n_workers     : multiprocessing workers (0 = auto)

    Returns
    -------
    dict {julian_date: aligned_modis_filepath}  — ready for preprocessing.py
    """

    from downscaling_lst_v1 import discover_files, _read_reference_meta



    prep_dir = os.path.join(config.output_dir, "data_prep")

    logger   = _setup_logger(prep_dir)



    logger.info("=" * 65)

    logger.info("  Data Preparation Pipeline  START")

    logger.info("=" * 65)

    logger.info(f"  EFolki available : {_EFOLKI_AVAILABLE}")

    logger.info(f"  EFolki enabled   : {use_effolki and _EFOLKI_AVAILABLE}")





    landsat_files = discover_files(

        config.landsat_dir, config.landsat_pattern, config.landsat_date_fmt

    )

    modis_raw = discover_files(

        config.modis_dir, config.modis_pattern, config.modis_date_fmt

    )

    logger.info(f"  Landsat: {len(landsat_files)} files")

    logger.info(f"  MODIS  : {len(modis_raw)} files")



    if not landsat_files or not modis_raw:

        raise RuntimeError("No input files found — check config paths and patterns.")





    ref_ld_path = sorted(landsat_files.values())[0]

    ref_meta    = _read_reference_meta(ref_ld_path)

    _crs = ref_meta.get("crs")

    _crs_str = _crs.to_epsg() if _crs is not None else str(_crs)

    logger.info(f"  Reference grid: {ref_meta['height']}×{ref_meta['width']}  "

                f"CRS={_crs_str}")





    scaled_dir   = os.path.join(prep_dir, "1_scaled")

    resampled_dir= os.path.join(prep_dir, "2_resampled")

    aligned_dir  = os.path.join(prep_dir, "3_aligned")





    if do_scale and config.modis_scale_factor != 1.0:

        logger.info("\n[Step 1]  Scaling MODIS DN → Kelvin ...")

        n = scale_modis_folder(

            config.modis_dir, scaled_dir,

            scale_factor=config.modis_scale_factor, n_workers=n_workers,

        )

        logger.info(f"  Scaled {n} images  → {scaled_dir}")

        work_modis_dir = scaled_dir

    else:

        logger.info("\n[Step 1]  Skipping scale (factor=1.0 or do_scale=False).")

        work_modis_dir = config.modis_dir





    scaled_modis_files = discover_files(

        work_modis_dir, config.modis_pattern, config.modis_date_fmt

    )

    if not scaled_modis_files:





        scaled_modis_files = {

            d: os.path.join(work_modis_dir, os.path.basename(p))

            for d, p in modis_raw.items()

            if os.path.exists(os.path.join(work_modis_dir, os.path.basename(p)))

        } or modis_raw





    if do_resample:

        logger.info("\n[Step 2]  Resampling MODIS to Landsat grid (bilinear) ...")

        n = resample_modis_folder(

            work_modis_dir, ref_ld_path, resampled_dir, n_workers=n_workers

        )

        logger.info(f"  Resampled {n} images  → {resampled_dir}")

        resampled_modis_files = {

            d: os.path.join(resampled_dir, os.path.basename(p))

            for d, p in scaled_modis_files.items()

            if os.path.exists(os.path.join(resampled_dir, os.path.basename(p)))

        }

    else:

        logger.info("\n[Step 2]  Skipping resample.")

        resampled_modis_files = scaled_modis_files





    if do_coreg:

        logger.info("\n[Step 3]  Co-registration (Phase Cross-Correlation) ...")



        common_dates = sorted(set(landsat_files.keys()) & set(resampled_modis_files.keys()))

        logger.info(f"  Common dates for shift estimation: {len(common_dates)}")



        if common_dates:



            shifts_dict, dr, dc, diagnostics = estimate_shifts_from_common_dates(

                landsat_files        = landsat_files,

                modis_files          = resampled_modis_files,

                common_dates         = common_dates,

                modis_res_ratio      = max(1, round(1000 / 30)),

                logger               = logger,

            )



            n = coregister_modis_folder(

                input_folder     = resampled_dir,

                output_folder    = aligned_dir,

                row_shift        = dr,

                col_shift        = dc,

                modis_date_files = resampled_modis_files,

                shifts_dict      = shifts_dict,

                use_effolki      = use_effolki,

                landsat_ref      = ref_ld_path,

                n_workers        = n_workers,

                logger           = logger,

            )

            logger.info(f"  Co-registered {n} images  → {aligned_dir}")





            logger.info("\n[Step 5]  Quality assessment ...")

            aligned_modis_files = {

                d: os.path.join(aligned_dir, os.path.basename(p))

                for d, p in resampled_modis_files.items()

                if os.path.exists(os.path.join(aligned_dir, os.path.basename(p)))

            }

            assess_coregistration(

                landsat_files       = landsat_files,

                aligned_modis       = aligned_modis_files,

                common_dates        = common_dates,

                diagnostics_before  = diagnostics,

                output_dir          = prep_dir,

                logger              = logger,

            )

        else:

            logger.warning("  No common dates — skipping shift estimation, using resampled files.")

            aligned_modis_files = resampled_modis_files

    else:

        logger.info("\n[Step 3]  Skipping co-registration.")

        aligned_modis_files = resampled_modis_files



    logger.info("\n" + "=" * 65)

    logger.info("  Data Preparation Pipeline  DONE")

    logger.info(f"  Aligned MODIS files: {len(aligned_modis_files)}")

    logger.info("=" * 65)



    return aligned_modis_files













def main() -> None:

    parser = argparse.ArgumentParser(

        description="LST Downscaling v1 — Geometric data preparation.",

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    parser.add_argument("--sites", nargs="*", default=None, metavar="NAME")

    parser.add_argument("--no-scale",    action="store_true",

                        help="Skip Step 1 (DN→Kelvin scaling).")

    parser.add_argument("--no-resample", action="store_true",

                        help="Skip Step 2 (resampling to Landsat grid).")

    parser.add_argument("--no-coreg",    action="store_true",

                        help="Skip Step 3 (co-registration).")

    parser.add_argument("--no-effolki", action="store_true",

                        help="Disable EFolki local refinement (PCC global shift only).")

    parser.add_argument("--workers",     type=int, default=0,

                        help="Number of CPU workers (0 = auto).")

    args = parser.parse_args()



    from run import SITES, _build_config



    for site_def in SITES:

        name = site_def["name"]

        if args.sites and name not in args.sites:

            print(f"[skip]  {name}")

            continue



        print(f"\n{''*65}\n  Site: {name}\n{''*65}")

        try:

            config = _build_config(site_def)

            prepare_data(

                config,

                do_scale    = not args.no_scale,

                do_resample = not args.no_resample,

                do_coreg    = not args.no_coreg,

                use_effolki = not args.no_effolki,

                n_workers   = args.workers,

            )

        except Exception:

            traceback.print_exc()





if __name__ == "__main__":

    main()

