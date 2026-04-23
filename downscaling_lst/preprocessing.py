

"""
preprocessing.py

Preprocessing pipeline for LST Downscaling v1.

TASKS

  Task 1  Auto-detect data format (DN / Kelvin / Celsius) and convert to Kelvin
  Task 2  Clean each Landsat scene  (physical range → cloud mask → dilation → coverage check)
  Task 3  Clean each MODIS scene    (scale+range → cloud mask → dilation)
  Task 4  Temporal Z-score filter   (cross-scene outlier detection)
  Task 5  Save cleaned outputs      (npy arrays, CSV report)

NOTE: Leave-one-out fusion validation is in loo_validation.ipynb.
      It must run AFTER harmonization — not here.

USAGE

  from preprocessing import preprocess_for_fusion

  arrays = preprocess_for_fusion(config)   # returns dict of clean arrays
  # feed arrays into run_downscaling(), then open loo_validation.ipynb

  # or run stand-alone from CLI:
  python preprocessing.py --sites lghaba
"""



from __future__ import annotations



import os

import csv

import logging

import argparse

import traceback

import warnings

from datetime import datetime

from typing import Dict, List, Optional, Tuple



import numpy as np

import rasterio

from rasterio.warp import reproject, Resampling

from scipy.ndimage import binary_dilation, uniform_filter

from tqdm import tqdm













def _setup_logger(output_dir: str, name: str = "preprocessing") -> logging.Logger:

    os.makedirs(output_dir, exist_ok=True)

    log_path = os.path.join(output_dir, f"{name}.log")

    logger   = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    if logger.handlers:

        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="w")

    fh.setFormatter(fmt)

    sh = logging.StreamHandler()

    sh.setFormatter(fmt)

    logger.addHandler(fh)

    logger.addHandler(sh)

    return logger













def _fast_local_std(arr: np.ndarray, window: int) -> np.ndarray:

    """
    Fast local standard deviation using the identity  Var = E[X²] - E[X]².
    Much faster than scipy generic_filter with np.nanstd.

    Parameters
    ----------
    arr    : 2-D float32 array  (NaN-filled invalid pixels)
    window : integer kernel size in pixels

    Returns
    -------
    std    : 2-D float32 array  (same shape; edges may be 0)
    """

    arr_f = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)

    ex  = uniform_filter(arr_f,         size=window, mode="reflect")

    ex2 = uniform_filter(arr_f ** 2,    size=window, mode="reflect")

    var = np.maximum(ex2 - ex ** 2, 0.0)

    return var.astype(np.float32) ** 0.5





def _dilate_mask(cloud_mask: np.ndarray, radius: int) -> np.ndarray:

    """
    Morphologically dilate a boolean cloud mask.

    Parameters
    ----------
    cloud_mask : [H, W] bool  — True = cloud / invalid
    radius     : dilation radius in pixels

    Returns
    -------
    dilated    : [H, W] bool
    """

    struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)

    return binary_dilation(cloud_mask, structure=struct)













def auto_detect_format(filepath: str) -> Tuple[str, float]:

    """
    Read a single GeoTIFF and decide whether its pixel values are:
      - Raw DN   (mean > 1 000)        → convert with  T(K) = DN × 0.00341802 + 149.0
      - Kelvin   (mean 200 – 400 K)    → no conversion needed
      - Celsius  (mean  0 –  80 °C)    → add 273.15

    Parameters
    ----------
    filepath : path to a GeoTIFF

    Returns
    -------
    (format_str, scale_offset)
      format_str   : one of "DN", "Kelvin", "Celsius"
      scale_offset : tuple (scale, offset) so that  T_K = raw * scale + offset
                     Kelvin  → (1.0,        0.0)
                     Celsius → (1.0,      273.15)
                     DN      → (0.00341802, 149.0)
    """

    with rasterio.open(filepath) as src:

        raw   = src.read(1).astype(np.float32)

        nodata = src.nodata



    if nodata is not None:

        raw = raw[raw != nodata]

    else:

        raw = raw[raw != 0]



    mean_val = float(np.nanmean(raw[raw > 0])) if raw.size > 0 else 0.0



    if mean_val > 1_000:

        fmt = "DN"

        return fmt, (0.00341802, 149.0)

    elif 200.0 <= mean_val <= 400.0:

        fmt = "Kelvin"

        return fmt, (1.0, 0.0)

    else:

        fmt = "Celsius"

        return fmt, (1.0, 273.15)





def convert_to_kelvin(raw: np.ndarray, fmt_info: Tuple[float, float]) -> np.ndarray:

    """Apply scale+offset to convert raw values to Kelvin."""

    scale, offset = fmt_info

    return raw.astype(np.float32) * scale + offset















_QA_FILL         = 0

_QA_CLOUD        = 3

_QA_CLOUD_SHADOW = 4

_QA_CLOUD_CONF   = 8



def _qa_cloud_mask(qa_arr: np.ndarray) -> np.ndarray:

    """
    Parse Landsat Collection-2 QA_PIXEL band.
    Returns True where cloud / shadow / fill is likely.

    Bits used: 0 (fill), 3 (cloud), 4 (cloud shadow), 8-9 (cloud confidence ≥ 2).
    """

    cloud  = (qa_arr >> _QA_CLOUD)        & 1

    shadow = (qa_arr >> _QA_CLOUD_SHADOW) & 1

    fill   = (qa_arr >> _QA_FILL)         & 1

    conf   = (qa_arr >> _QA_CLOUD_CONF)   & 3

    return (cloud.astype(bool) | shadow.astype(bool) | fill.astype(bool)

            | (conf >= 2))





def _statistical_cloud_landsat(lst_k: np.ndarray,

                                cold_threshold_k: float = 15.0,

                                gradient_threshold_k: float = 8.0) -> np.ndarray:

    """
    Statistical cloud / shadow detector for a single Landsat image when no
    QA_PIXEL file is available.

    A pixel is flagged as cloudy if:
      (a) it is more than *cold_threshold_k* K below the scene mean, OR
      (b) the local Laplacian gradient amplitude is > *gradient_threshold_k* K

    Parameters
    ----------
    lst_k                : [H, W] float32 LST in Kelvin (NaN = already invalid)
    cold_threshold_k     : cold anomaly offset in K           (default 15 K)
    gradient_threshold_k : Laplacian gradient threshold in K  (default  8 K)

    Returns
    -------
    cloud_mask : [H, W] bool  — True = suspect cloud / shadow
    """

    valid = np.isfinite(lst_k)

    if not valid.any():

        return ~valid



    scene_mean = float(np.nanmean(lst_k))

    cold_flag  = (lst_k < scene_mean - cold_threshold_k) & valid







    local_mean = uniform_filter(np.where(valid, lst_k, scene_mean).astype(np.float64),

                                size=3, mode="reflect").astype(np.float32)

    lap_flag   = (np.abs(lst_k - local_mean) > gradient_threshold_k) & valid



    return cold_flag | lap_flag





def _reflectance_cloud_mask(

    bands_filepath: str,

    ref_shape:      Tuple[int, int],

    ref_transform,

    ref_crs,

    hot_thresh:       float = 0.08,

    vis_thresh:       float = 0.08,

    whiteness_thresh: float = 0.70,

    snow_ndsi_thresh: float = 0.40,

    snow_nir_thresh:  float = 0.15,

) -> np.ndarray:

    """
    Multi-spectral cloud / haze detector from Landsat Collection-2 SR bands.

    Two complementary tests (union):

    1. **HOT** (Haze Optimized Transform — Zhang et al. 2002):
         HOT = SR_B2 − 0.5 × SR_B4  >  hot_thresh
       Detects hazy and thin-cloud pixels where the blue channel is elevated
       relative to red.

    2. **Whiteness + brightness** (Fmask — Zhu & Woodcock 2012):
         whiteness  = (|B2−μ| + |B3−μ| + |B4−μ|) / μ   where μ = (B2+B3+B4)/3
         cloud if  whiteness < whiteness_thresh  AND  μ > vis_thresh
       Clouds are spectrally flat (white) and bright across visible bands.

    Snow / ice pixels are excluded using NDSI to avoid false positives:
         NDSI = (B3 − B6) / (B3 + B6)  >  snow_ndsi_thresh  AND  B5 > snow_nir_thresh

    All thresholds calibrated for SR reflectance in [0, 1] (C2 L2 scaling).

    Parameters
    ----------
    bands_filepath  : 7-band GeoTIFF (SR_B1–B7, reflectance 0–1)
    ref_shape       : (H, W) of the LST reference grid
    ref_transform   : rasterio affine transform of the LST reference
    ref_crs         : rasterio CRS of the LST reference

    Returns
    -------
    cloud_mask : [H, W] bool — True = cloud / haze pixel
    """

    H, W = ref_shape



    with rasterio.open(bands_filepath) as src:

        b2 = src.read(2).astype(np.float32)

        b3 = src.read(3).astype(np.float32)

        b4 = src.read(4).astype(np.float32)

        b5 = src.read(5).astype(np.float32)

        b6 = src.read(6).astype(np.float32)

        bnd_transform = src.transform

        bnd_crs       = src.crs





    if b2.shape != (H, W):

        def _reproj(arr: np.ndarray) -> np.ndarray:

            dst = np.empty((H, W), dtype=np.float32)

            reproject(

                source        = arr,

                destination   = dst,

                src_transform = bnd_transform,

                src_crs       = bnd_crs,

                dst_transform = ref_transform,

                dst_crs       = ref_crs,

                resampling    = Resampling.bilinear,

            )

            return dst

        b2 = _reproj(b2); b3 = _reproj(b3); b4 = _reproj(b4)

        b5 = _reproj(b5); b6 = _reproj(b6)





    valid_sr = (b2 > 0) | (b3 > 0) | (b4 > 0)





    hot_flag = (b2 - 0.5 * b4 > hot_thresh) & valid_sr





    mean_vis   = (b2 + b3 + b4) / 3.0

    safe_mean  = np.where(mean_vis > 0, mean_vis, 1e-6)

    whiteness  = (np.abs(b2 - mean_vis) + np.abs(b3 - mean_vis)

                  + np.abs(b4 - mean_vis)) / safe_mean

    white_flag = (whiteness < whiteness_thresh) & (mean_vis > vis_thresh) & valid_sr



    cloud = hot_flag | white_flag





    denom = b3 + b6

    ndsi  = np.where(denom > 0, (b3 - b6) / denom, 0.0)

    snow  = (ndsi > snow_ndsi_thresh) & (b5 > snow_nir_thresh)

    cloud = cloud & ~snow



    return cloud





def clean_landsat_scene(

    filepath:             str,

    valid_min:            float = 270.0,

    valid_max:            float = 338.0,

    qa_filepath:          Optional[str] = None,

    bands_filepath:       Optional[str] = None,

    dilation_radius:      int   = 3,

    min_coverage_pct:     float = 10.0,

    cold_threshold_k:     float = 15.0,

    gradient_threshold_k: float = 8.0,

    fmt_info:             Optional[Tuple[float, float]] = None,

) -> Tuple[np.ndarray, np.ndarray, dict]:

    """
    Full 5-step Landsat cleaning pipeline for a single scene.

    Steps
    -----
    1. Physical range filter  (always applied)
       Pixels < valid_min or > valid_max → NaN
    2. Cloud / shadow mask    (conditional)
       IF qa_filepath exists → parse QA_PIXEL bits (CFmask C2)
       ELSE                  → statistical cold-anomaly + Laplacian detection
    3. Reflectance cloud refinement  (optional — requires bands_filepath)
       HOT transform (Zhang 2002) + Fmask whiteness (Zhu & Woodcock 2012)
       applied on SR B2–B6; snow excluded via NDSI.
       Union with Step 2 mask — catches thin cloud missed by CFmask.
    4. Morphological dilation of combined mask (radius = dilation_radius px)
    5. Coverage check         (warn if < min_coverage_pct % valid pixels)

    Parameters
    ----------
    filepath             : Landsat LST GeoTIFF path
    valid_min / max      : physical Kelvin range filter (default 270–338 K)
    qa_filepath          : optional QA_PIXEL GeoTIFF path (Collection-2)
    bands_filepath       : optional 7-band SR GeoTIFF (B1-B7, reflectance 0-1)
    dilation_radius      : cloud dilation half-width in pixels
    min_coverage_pct     : minimum % valid pixels to accept the scene
    cold_threshold_k     : statistical cloud — cold anomaly threshold
    gradient_threshold_k : statistical cloud — Laplacian gradient threshold
    fmt_info             : (scale, offset) from auto_detect_format(); if None,
                           auto-detection is run on the fly

    Returns
    -------
    lst_clean  : [H, W] float32   — cleaned LST in Kelvin (invalid pixels → NaN)
    valid_mask : [H, W] bool      — True = valid clear pixel after all steps
    info       : dict with keys: filepath, format, n_total, n_physical_fail,
                                 n_cloud, n_refl_cloud, n_dilated, n_valid,
                                 coverage_pct, accepted, mask_used
    """

    with rasterio.open(filepath) as src:

        raw   = src.read(1).astype(np.float32)

        nodata = src.nodata





    if nodata is not None:

        raw[raw == nodata] = np.nan





    if fmt_info is None:

        _, fmt_info = auto_detect_format(filepath)

    scale, offset = fmt_info

    lst_k = raw * scale + offset



    H, W     = lst_k.shape

    n_total  = H * W





    physical_bad = ~np.isfinite(lst_k) | (lst_k < valid_min) | (lst_k > valid_max)

    lst_k[physical_bad] = np.nan

    n_physical_fail = int(physical_bad.sum())





    if qa_filepath is not None and os.path.isfile(qa_filepath):

        with rasterio.open(qa_filepath) as qa:

            qa_arr = qa.read(1)

        cloud_mask = _qa_cloud_mask(qa_arr)

    else:

        cloud_mask = _statistical_cloud_landsat(

            lst_k, cold_threshold_k, gradient_threshold_k

        )



    n_cloud = int(cloud_mask.sum())





    n_refl_cloud = 0

    if bands_filepath is not None and os.path.isfile(bands_filepath):

        with rasterio.open(filepath) as ref_src:

            ref_transform = ref_src.transform

            ref_crs       = ref_src.crs

        try:

            refl_mask = _reflectance_cloud_mask(

                bands_filepath, (H, W), ref_transform, ref_crs,

            )

            extra         = refl_mask & ~cloud_mask

            n_refl_cloud  = int(extra.sum())

            cloud_mask    = cloud_mask | refl_mask

        except Exception:

            pass



    lst_k[cloud_mask] = np.nan





    if dilation_radius > 0:

        all_bad    = ~np.isfinite(lst_k)

        dilated    = _dilate_mask(all_bad, dilation_radius)

        new_masked = dilated & ~all_bad

        lst_k[new_masked] = np.nan

        n_dilated = int(new_masked.sum())

    else:

        n_dilated = 0





    valid_mask   = np.isfinite(lst_k)

    n_valid      = int(valid_mask.sum())

    coverage_pct = 100.0 * n_valid / n_total

    accepted     = coverage_pct >= min_coverage_pct



    info = dict(

        filepath        = filepath,

        n_total         = n_total,

        n_physical_fail = n_physical_fail,

        n_cloud         = n_cloud,

        n_refl_cloud    = n_refl_cloud,

        n_dilated       = n_dilated,

        n_valid         = n_valid,

        coverage_pct    = round(coverage_pct, 2),

        accepted        = accepted,

        mask_used       = qa_filepath is not None and os.path.isfile(qa_filepath or ""),

        refl_mask_used  = bands_filepath is not None and os.path.isfile(bands_filepath or ""),

    )

    return lst_k, valid_mask, info













def _statistical_cloud_modis(lst_k: np.ndarray,

                              cold_threshold_k: float = 12.0,

                              uniformity_std_k: float = 3.0,

                              uniformity_window: int  = 5) -> np.ndarray:

    """
    Statistical cloud detector for a single MODIS scene.

    A pixel is flagged if:
      (a) it is more than *cold_threshold_k* K below the scene mean (cold anomaly), OR
      (b) its local standard deviation exceeds *uniformity_std_k* K (cloud edge texture)

    Parameters
    ----------
    lst_k             : [H, W] float32 LST in Kelvin
    cold_threshold_k  : cold anomaly offset threshold
    uniformity_std_k  : local std uniformity threshold
    uniformity_window : window size for local std

    Returns
    -------
    cloud_mask : [H, W] bool
    """

    valid = np.isfinite(lst_k)

    if not valid.any():

        return ~valid



    scene_mean = float(np.nanmean(lst_k))

    cold_flag  = (lst_k < scene_mean - cold_threshold_k) & valid



    local_std = _fast_local_std(lst_k, window=uniformity_window)

    std_flag  = (local_std > uniformity_std_k) & valid



    return cold_flag | std_flag





def clean_modis_scene(

    filepath:          str,

    scale_factor:      float           = 0.02,

    valid_min:         float           = 270.0,

    valid_max:         float           = 338.0,

    qc_filepath:       Optional[str]   = None,

    dilation_radius:   int             = 2,

    cold_threshold_k:  float           = 12.0,

    uniformity_std_k:  float           = 3.0,

    uniformity_window: int             = 5,

) -> Tuple[np.ndarray, np.ndarray, dict]:

    """
    Full 3-step MODIS cleaning pipeline for a single raw scene.

    Steps
    -----
    1. Scale + physical range filter
       raw × scale_factor → K;  out-of-range → NaN;  raw==0 → NaN (no observation)
    2. Cloud / QC mask    (conditional)
       IF qc_filepath exists → parse QC_Day bits (bits 0-1 quality, bit 10 emissivity)
       ELSE                  → statistical detection
    3. Morphological dilation (radius = dilation_radius px)

    Parameters
    ----------
    filepath          : raw MOD11A1 (uint16) or already-scaled GeoTIFF
    scale_factor      : multiply raw → Kelvin (0.02 for MOD11A1; 1.0 if already K)
    valid_min / max   : physical Kelvin range
    qc_filepath       : optional MOD11A1 QC_Day GeoTIFF (unused band in standard products)
    dilation_radius   : cloud dilation half-width in pixels

    Returns
    -------
    lst_clean  : [H, W] float32  in Kelvin
    valid_mask : [H, W] bool
    info       : dict
    """

    with rasterio.open(filepath) as src:

        raw    = src.read(1).astype(np.float32)

        nodata = src.nodata



    H, W    = raw.shape

    n_total = H * W





    raw_zero = (raw == 0)

    lst_k = raw * scale_factor

    lst_k[raw_zero] = np.nan

    if nodata is not None:

        lst_k[raw == nodata] = np.nan



    out_of_range = np.isfinite(lst_k) & ((lst_k < valid_min) | (lst_k > valid_max))

    lst_k[out_of_range] = np.nan

    n_physical_fail = int(raw_zero.sum()) + int(out_of_range.sum())





    if qc_filepath is not None and os.path.isfile(qc_filepath):

        with rasterio.open(qc_filepath) as qc_src:

            qc_arr = qc_src.read(1).astype(np.uint16)

            qc_transform = qc_src.transform

            qc_crs       = qc_src.crs







        if qc_arr.shape != (H, W):

            with rasterio.open(filepath) as lst_src:

                dst_transform = lst_src.transform

                dst_crs       = lst_src.crs

            qc_reproj = np.empty((H, W), dtype=np.uint16)

            reproject(

                source      = qc_arr,

                destination = qc_reproj,

                src_transform  = qc_transform,

                src_crs        = qc_crs,

                dst_transform  = dst_transform,

                dst_crs        = dst_crs,

                resampling     = Resampling.nearest,

            )

            qc_arr = qc_reproj









        quality_bad = ((qc_arr & 0b11) >= 2)

        emiss_bad   = ((qc_arr >> 10) & 1).astype(bool)

        cloud_mask  = quality_bad | emiss_bad

    else:

        cloud_mask = _statistical_cloud_modis(

            lst_k, cold_threshold_k, uniformity_std_k, uniformity_window

        )



    n_cloud = int(cloud_mask.sum())

    lst_k[cloud_mask] = np.nan





    if dilation_radius > 0:

        all_bad    = ~np.isfinite(lst_k)

        dilated    = _dilate_mask(all_bad, dilation_radius)

        new_masked = dilated & ~all_bad

        lst_k[new_masked] = np.nan

        n_dilated = int(new_masked.sum())

    else:

        n_dilated = 0



    valid_mask   = np.isfinite(lst_k)

    n_valid      = int(valid_mask.sum())

    coverage_pct = 100.0 * n_valid / n_total



    info = dict(

        filepath       = filepath,

        n_total        = n_total,

        n_physical_fail= n_physical_fail,

        n_cloud        = n_cloud,

        n_dilated      = n_dilated,

        n_valid        = n_valid,

        coverage_pct   = round(coverage_pct, 2),

        mask_used      = qc_filepath is not None and os.path.isfile(qc_filepath or ""),

    )

    return lst_k, valid_mask, info













def temporal_zscore_filter(

    data:       np.ndarray,

    valid_mask: np.ndarray,

    threshold:  float = 2.5,

    min_obs:    int   = 3,

) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    """
    Cross-scene outlier detection using per-pixel temporal Z-score.

    For each pixel (h, w), compute:
        Z = |T - temporal_mean| / temporal_std

    Flag pixels where Z > threshold as outliers.

    Parameters
    ----------
    data       : [N, H, W] float32  LST in Kelvin  (invalid pixels → NaN or 0)
    valid_mask : [N, H, W] bool     True = valid pixel
    threshold  : Z-score threshold for flagging outliers (default 2.5)
    min_obs    : minimum number of observations per pixel to run the test;
                 fewer → pixel always kept as-is

    Returns
    -------
    data_out      : [N, H, W] float32   — same as input with outliers → NaN
    valid_out     : [N, H, W] bool      — updated validity mask
    outlier_flags : [N, H, W] bool      — True where outlier was detected
    """

    N, H, W   = data.shape

    data_f    = data.astype(np.float32).copy()

    data_f[~valid_mask] = np.nan







    with np.errstate(all="ignore"), warnings.catch_warnings():

        warnings.simplefilter("ignore")

        t_mean = np.nanmean(data_f, axis=0)

        t_std  = np.nanstd( data_f, axis=0)

        n_obs  = np.sum(valid_mask, axis=0)





    safe_std = np.where((t_std > 0) & (n_obs >= min_obs), t_std, np.inf)



    z_score = np.abs(data_f - t_mean[np.newaxis]) / safe_std[np.newaxis]



    outlier_flags = valid_mask & (z_score > threshold)



    data_f[outlier_flags] = np.nan

    valid_out = valid_mask & ~outlier_flags



    return data_f, valid_out, outlier_flags















def save_cleaned_outputs(

    output_dir:   str,

    dataLD_clean: np.ndarray,

    clrLD:        np.ndarray,

    dataMD_clean: np.ndarray,

    clrMD:        np.ndarray,

    Ldates:       np.ndarray,

    Ddates:       np.ndarray,

    ld_report:    List[dict],

    md_report:    List[dict],

    logger:       logging.Logger,

) -> None:

    """
    Persist cleaned arrays and the cleaning report to *output_dir*/cleaned/.

    Files written
    -------------
    cleaned/dataLD_clean.npy    — Landsat [N_ld, H, W] float32
    cleaned/clrLD.npy           — Landsat validity  [N_ld, H, W] bool
    cleaned/Ldates.npy          — Landsat date vector [N_ld] int64
    cleaned/dataMD_clean.npy    — MODIS   [N_md, H, W] float32
    cleaned/clrMD.npy           — MODIS   validity  [N_md, H, W] bool
    cleaned/Ddates.npy          — MODIS   date vector [N_md] int64
    cleaned/cleaning_report.csv — per-scene cleaning statistics
    """

    clean_dir = os.path.join(output_dir, "cleaned")

    os.makedirs(clean_dir, exist_ok=True)



    def _save(fname, arr):

        path = os.path.join(clean_dir, fname)

        np.save(path, arr)

        logger.info(f"  Saved {fname}  shape={arr.shape}  dtype={arr.dtype}")



    _save("dataLD_clean.npy", dataLD_clean.astype(np.float32))

    _save("clrLD.npy",        clrLD.astype(bool))

    _save("Ldates.npy",       Ldates.astype(np.int64))

    _save("dataMD_clean.npy", dataMD_clean.astype(np.float32))

    _save("clrMD.npy",        clrMD.astype(bool))

    _save("Ddates.npy",       Ddates.astype(np.int64))





    report_path = os.path.join(clean_dir, "cleaning_report.csv")

    all_records = (

        [{"sensor": "Landsat", **r} for r in ld_report]

        + [{"sensor": "MODIS",   **r} for r in md_report]

    )

    if all_records:

        seen = set()

        ordered_keys = []

        for rec in all_records:

            for k in rec:

                if k not in seen:

                    seen.add(k)

                    ordered_keys.append(k)

        fieldnames = ordered_keys

        with open(report_path, "w", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=fieldnames)

            writer.writeheader()

            writer.writerows(all_records)

        logger.info(f"  Saved cleaning_report.csv  ({len(all_records)} rows)")













def preprocess_for_fusion(

    config,

    save_outputs:  bool  = True,

    zscore_thresh: float = 2.5,

    ld_valid_min:  float = 270.0,

    ld_valid_max:  float = 338.0,

    ld_dilation:   int   = 3,

    ld_coverage:   float = 10.0,

    md_valid_min:  float = 270.0,

    md_valid_max:  float = 338.0,

    md_dilation:   int   = 2,

) -> dict:

    """
    Preprocessing orchestrator.  Runs Tasks 1-5 and returns cleaned arrays
    ready to feed into `run_downscaling()`.

    LOO fusion validation is NOT done here — open loo_validation.ipynb after
    running the full pipeline (preprocessing → harmonization → fusion).

    Parameters
    ----------
    config        : Config object (landsat_dir, modis_dir, output_dir, patterns, etc.)
    save_outputs  : save npy / csv to output_dir/cleaned/  (default True)
    zscore_thresh : temporal Z-score threshold for cross-scene outlier removal
    ld_valid_min/max, ld_dilation, ld_coverage : Landsat cleaning parameters
    md_valid_min/max, md_dilation              : MODIS   cleaning parameters

    Returns
    -------
    dict with keys:
      dataLD    : [N_ld, 1, H, W] float32   Landsat LST  (invalid → 0)
      clrLD     : [N_ld,    H, W] bool
      Ldates    : [N_ld]          int64
      dataMD    : [N_md, 1, H, W] float32   MODIS LST
      clrMD     : [N_md,    H, W] bool
      Ddates    : [N_md]          int64
      ref_meta  : rasterio metadata dict (CRS / transform of Landsat grid)
      ld_report : list of per-scene cleaning dicts
      md_report : list of per-scene cleaning dicts
    """

    from downscaling_lst_v1 import discover_files, _read_reference_meta, _resample_to_reference



    out_dir = config.output_dir

    logger  = _setup_logger(os.path.join(out_dir, "cleaned"), name="preprocessing")

    logger.info("=" * 60)

    logger.info("  Preprocessing pipeline  START")

    logger.info("=" * 60)





    landsat_files = discover_files(

        config.landsat_dir, config.landsat_pattern, config.landsat_date_fmt

    )

    modis_files = discover_files(

        config.modis_dir, config.modis_pattern, config.modis_date_fmt

    )

    logger.info(f"  Landsat files found : {len(landsat_files)}")

    logger.info(f"  MODIS   files found : {len(modis_files)}")









    _ld_parent = os.path.dirname(os.path.normpath(config.landsat_dir))



    _qa_dir  = getattr(config, "landsat_qa_dir",       None) or os.path.join(_ld_parent, "mask")

    _qa_pat  = getattr(config, "landsat_qa_pattern",   None) or "Landsat_QA_{date}.tif"

    _bn_dir  = getattr(config, "landsat_bands_dir",    None) or os.path.join(_ld_parent, "bands")

    _bn_pat  = getattr(config, "landsat_bands_pattern",None) or "Landsat_bands_{date}.tif"



    qa_files = (

        discover_files(_qa_dir, _qa_pat, config.landsat_date_fmt)

        if _qa_dir and os.path.isdir(_qa_dir) else {}

    )

    bands_files = (

        discover_files(_bn_dir, _bn_pat, config.landsat_date_fmt)

        if _bn_dir and os.path.isdir(_bn_dir) else {}

    )

    logger.info(f"  Landsat QA   files  : {len(qa_files)}"

                f"  (in {_qa_dir})")

    logger.info(f"  Landsat SR-bands    : {len(bands_files)}"

                f"  (in {_bn_dir})")



    if not landsat_files:

        raise RuntimeError(f"No Landsat files matched in {config.landsat_dir!r}")

    if not modis_files:

        raise RuntimeError(f"No MODIS files matched in {config.modis_dir!r}")





    ref_path = sorted(landsat_files.values())[0]

    ref_meta = _read_reference_meta(ref_path)

    H, W     = ref_meta["height"], ref_meta["width"]

    logger.info(f"  Reference grid: {H}×{W}  CRS={ref_meta['crs']}")









    logger.info("" * 40)

    logger.info("  TASK 1+2  Landsat cleaning")



    Ldates_list   = sorted(landsat_files.keys())

    ld_clean_list = []

    clr_ld_list   = []

    ld_report     = []

    skipped_ld    = []



    for d in tqdm(Ldates_list, desc="  Landsat cleaning", unit="img"):

        fpath       = landsat_files[d]

        qa_fpath    = qa_files.get(d)

        bands_fpath = bands_files.get(d)





        fmt_str, fmt_info = auto_detect_format(fpath)





        lst_k, vmask, info = clean_landsat_scene(

            fpath,

            valid_min        = ld_valid_min,

            valid_max        = ld_valid_max,

            qa_filepath      = qa_fpath,

            bands_filepath   = bands_fpath,

            dilation_radius  = ld_dilation,

            min_coverage_pct = ld_coverage,

            fmt_info         = fmt_info,

        )

        info["date"]   = d

        info["format"] = fmt_str

        ld_report.append(info)



        if not info["accepted"]:

            logger.warning(

                f"    Landsat {d}  coverage={info['coverage_pct']:.1f}% — REJECTED"

            )

            skipped_ld.append(d)

            continue



        refl_tag = (f"  refl_extra={info['n_refl_cloud']}"

                    if info.get("refl_mask_used") else "")

        logger.info(

            f"    Landsat {d}  fmt={fmt_str}  "

            f"qa={'Y' if info['mask_used'] else 'N'}  "

            f"cloud={info['n_cloud']}  {refl_tag}  "

            f"valid={info['n_valid']}/{info['n_total']}  "

            f"({info['coverage_pct']:.1f}%)"

        )

        ld_clean_list.append(lst_k)

        clr_ld_list.append(vmask)



    if not ld_clean_list:

        raise RuntimeError("All Landsat scenes were rejected — check valid_min/max or dilation settings.")



    Ldates_kept = np.array([d for d in Ldates_list if d not in skipped_ld], dtype=np.int64)

    dataLD_3d   = np.stack(ld_clean_list, axis=0)

    clrLD_3d    = np.stack(clr_ld_list,   axis=0)









    logger.info("" * 40)

    logger.info("  TASK 1+3  MODIS cleaning")



    Ddates_list   = sorted(modis_files.keys())

    md_clean_list = []

    clr_md_list   = []

    md_report     = []





    qc_files: dict = {}

    modis_qc_dir     = getattr(config, "modis_qc_dir",     None)

    modis_qc_pattern = getattr(config, "modis_qc_pattern", None)

    if modis_qc_dir and modis_qc_pattern:

        qc_files = discover_files(modis_qc_dir, modis_qc_pattern, config.modis_date_fmt)

        logger.info(f"  MODIS QC files found: {len(qc_files)}")

    else:

        logger.info("  MODIS QC files: not configured — using statistical cloud detection")



    for d in tqdm(Ddates_list, desc="  MODIS   cleaning", unit="img"):

        fpath    = modis_files[d]

        qc_fpath = qc_files.get(d, None)



        lst_k, vmask, info = clean_modis_scene(

            fpath,

            scale_factor     = config.modis_scale_factor,

            valid_min        = md_valid_min,

            valid_max        = md_valid_max,

            qc_filepath      = qc_fpath,

            dilation_radius  = md_dilation,

        )

        info["date"] = d

        md_report.append(info)

        md_clean_list.append(lst_k)

        clr_md_list.append(vmask)



    Ddates_arr  = np.array(Ddates_list, dtype=np.int64)

    dataMD_3d   = np.stack(md_clean_list, axis=0)

    clrMD_3d    = np.stack(clr_md_list,   axis=0)





    avg_md_cov = np.mean([r["coverage_pct"] for r in md_report])

    logger.info(

        f"  MODIS  {len(Ddates_list)} scenes,  avg coverage {avg_md_cov:.1f}%"

    )









    logger.info("" * 40)

    logger.info(f"  TASK 4  Temporal Z-score  threshold={zscore_thresh}")



    dataLD_filt, clrLD_filt, ld_outliers = temporal_zscore_filter(

        dataLD_3d, clrLD_3d, threshold=zscore_thresh

    )

    n_ld_out = int(ld_outliers.sum())

    logger.info(f"    Landsat: {n_ld_out} outlier pixels removed")



    dataMD_filt, clrMD_filt, md_outliers = temporal_zscore_filter(

        dataMD_3d, clrMD_3d, threshold=zscore_thresh

    )

    n_md_out = int(md_outliers.sum())

    logger.info(f"    MODIS:   {n_md_out} outlier pixels removed")









    logger.info("" * 40)

    logger.info("  Reprojecting MODIS to Landsat reference grid ...")



    md_reproj_list = []

    clr_md_reproj  = []



    for i, d in enumerate(tqdm(Ddates_list, desc="  MODIS reproject", unit="img")):





        arr_reproj = _resample_to_reference(

            modis_files[d], ref_meta, scale_factor=config.modis_scale_factor

        )





        mask_float = dataMD_filt[i].astype(np.float32)

        mask_float[~clrMD_filt[i]] = np.nan



        mask_reproj = np.full((1, H, W), fill_value=np.nan, dtype=np.float32)

        with rasterio.open(modis_files[d]) as src:

            src_transform = src.transform

            src_crs       = src.crs

        reproject(

            source        = mask_float,

            destination   = mask_reproj[0],

            src_transform = src_transform,

            src_crs       = src_crs,

            dst_transform = ref_meta["transform"],

            dst_crs       = ref_meta["crs"],

            resampling    = Resampling.nearest,

            src_nodata    = np.nan,

            dst_nodata    = np.nan,

        )

        clr_reproj_i = np.isfinite(mask_reproj[0]) & np.isfinite(arr_reproj[0])

        arr_reproj[0][~clr_reproj_i] = np.nan

        md_reproj_list.append(arr_reproj[0])

        clr_md_reproj.append(clr_reproj_i)



    dataMD_reproj = np.stack(md_reproj_list, axis=0)

    clrMD_reproj  = np.stack(clr_md_reproj,  axis=0)









    if save_outputs:

        logger.info("" * 40)

        logger.info("  TASK 5  Saving cleaned outputs")

        save_cleaned_outputs(

            output_dir   = out_dir,

            dataLD_clean = dataLD_filt,

            clrLD        = clrLD_filt,

            dataMD_clean = dataMD_reproj,

            clrMD        = clrMD_reproj,

            Ldates       = Ldates_kept,

            Ddates       = Ddates_arr,

            ld_report    = ld_report,

            md_report    = md_report,

            logger       = logger,

        )



    logger.info("=" * 60)

    logger.info("  Preprocessing pipeline  DONE")

    logger.info("=" * 60)





    dataLD_out = np.where(clrLD_filt,   dataLD_filt,   0.0)[:, np.newaxis].astype(np.float32)

    dataMD_out = np.where(clrMD_reproj, dataMD_reproj, 0.0)[:, np.newaxis].astype(np.float32)



    return dict(

        dataLD    = dataLD_out,

        clrLD     = clrLD_filt,

        Ldates    = Ldates_kept,

        dataMD    = dataMD_out,

        clrMD     = clrMD_reproj,

        Ddates    = Ddates_arr,

        ref_meta  = ref_meta,

        ld_report = ld_report,

        md_report = md_report,

    )













def main() -> None:

    parser = argparse.ArgumentParser(

        description="LST Downscaling v1 — Preprocessing pipeline.",

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    parser.add_argument(

        "--sites", nargs="*", default=None, metavar="NAME",

        help="Site names to process (space-separated). Omit to run all sites.",

    )

    parser.add_argument(

        "--no-save", action="store_true",

        help="Do not write output files (dry run).",

    )

    parser.add_argument(

        "--zscore", type=float, default=2.5, metavar="THRESH",

        help="Temporal Z-score threshold for cross-scene outlier removal.",

    )

    args = parser.parse_args()





    try:

        import sys

        sys.path.insert(0, os.path.dirname(__file__))

        from run import SITES, _build_config

    except ImportError as e:

        print(f"ERROR: could not import from run.py — {e}")

        raise SystemExit(1)



    sites_filter = args.sites or []

    results = {}



    for site_def in SITES:

        name = site_def["name"]

        if sites_filter and name not in sites_filter:

            print(f"[skip]  {name}")

            continue



        print(f"\n{'='*60}")

        print(f"  Preprocessing site: {name}")

        print(f"{'='*60}")



        try:

            config = _build_config(site_def)

            preprocess_for_fusion(

                config,

                save_outputs  = not args.no_save,

                zscore_thresh = args.zscore,

            )

            results[name] = "OK"

        except KeyboardInterrupt:

            results[name] = "INTERRUPTED"

            break

        except Exception:

            results[name] = "FAILED"

            traceback.print_exc()



    print(f"\n{'='*60}")

    print("  Preprocessing Summary")

    print(f"{'='*60}")

    for name, status in results.items():

        mark = "v" if status == "OK" else "x"

        print(f"  {mark}  {name:<20}  {status}")





if __name__ == "__main__":

    main()

