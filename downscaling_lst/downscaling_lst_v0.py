

"""
downscaling_lst_v0.py

LST Downscaling v0: fuses Landsat LST (30 m, sparse) with MODIS/S3 LST (1 km, dense)
to produce 30 m resolution LST at MODIS temporal frequency.

Algorithm
---------
  Stage 1 – File discovery    : scan folders with user-supplied naming patterns
  Stage 2 – Data loading      : read GeoTIFFs, resample coarse to fine grid
  Stage 3 – Harmonization     : multi-scale patch regression aligns coarse to fine scale
  Stage 4 – ROBOT Fusion      : sparse-coding (LASSO) per sliding patch predicts 30 m LST

CLI usage
---------
  python downscaling_lst_v0.py \\
      --landsat-dir  data/landsat/ \\
      --modis-dir    data/modis/   \\
      --output-dir   data/output/  \\
      --landsat-pattern "Landsat_LST_{date}.tif" \\
      --modis-pattern   "MOD11A1_LST_{date}.tif" \\
      --landsat-date-fmt "%Y-%m-%d"              \\
      --modis-date-fmt   "%Y-%m-%d"

Programmatic usage
------------------
  from downscaling_lst_v0 import Config, run_downscaling
  config = Config(
      landsat_dir="data/landsat/", modis_dir="data/modis/", output_dir="data/output/",
      landsat_pattern="Landsat_LST_{date}.tif",
      modis_pattern="MOD11A1_LST_{date}.tif",
  )
  run_downscaling(config)
"""



import os

import re

import gc

import math

import logging

import argparse

from datetime import datetime

from typing import Dict, List, Optional, Tuple



import numpy as np

import rasterio

from rasterio.warp import reproject, Resampling

from tqdm import tqdm



try:

    import spams

except ImportError:

    raise ImportError(

        "SPAMS library is required.\n"

        "  pip install:   pip install spams-bin\n"

        "  conda install: conda install -c conda-forge python-spams"

    )













class Config:

    """
    Single place for every tunable parameter.

    Required
    --------
    landsat_dir      : folder containing Landsat LST GeoTIFFs
    modis_dir        : folder containing MODIS / S3 LST GeoTIFFs
    output_dir       : where to write the downscaled GeoTIFFs
    landsat_pattern  : filename template with {date}, e.g. "Landsat_LST_{date}.tif"
    modis_pattern    : filename template with {date}, e.g. "MOD11A1_LST_{date}.tif"

    Date formats (strftime strings)
    --------------------------------
    landsat_date_fmt : default "%Y-%m-%d"   → 2023-06-15
    modis_date_fmt   : default "%Y%j"       → 2023166  (Julian day)
                       or     "%Y-%m-%d"    → 2023-06-15

    LST validity (Kelvin)
    ----------------------
    lst_valid_min    : default 250 K  — below this value is treated as cloud / fill
    lst_valid_max    : default 340 K  — above this value is treated as cloud / fill

    Target dates
    ------------
    target_dates     : list of YYYYDDD integers to fuse; None = all MODIS dates

    Harmonization
    -------------
    harmoniz_val_thresh      : (lo, hi) LS/MODIS ratio range accepted as valid (default 0.97–1.03)
    harmoniz_valid_coef_range: (lo, hi) range for an accepted OLS coefficient   (default 0.80–1.20)
    harmoniz_decayRatio      : patch-size shrinkage per scale iteration          (default 0.73)
    harmoniz_minPatchSize    : smallest patch in pixels during harmonization      (default 50)
    harmoniz_series_minVal   : min valid pixels needed for time-series fit       (default 500)
    harmoniz_pair_minVal     : min valid pixels needed for per-image fit         (default 100)

    ROBOT Fusion
    ------------
    period_days   : ±window around target date to select training pairs          (default 150)
    bSize         : patch size for sliding-window fusion in pixels               (default 20)
    step          : stride of the sliding window in pixels                       (default 5)
    ROBOT_beta    : weight of the Landsat spatial prior in LASSO                 (default 1.0)
    ROBOT_lambda1 : LASSO L1 regularization strength                             (default 3.0)
    ROBOT_thresh  : (lo, hi) acceptable coeff sum; outside → residual correction (default 0.95–1.05)
    """



    def __init__(

        self,



        landsat_dir:     str,

        modis_dir:       str,

        output_dir:      str,

        landsat_pattern: str,

        modis_pattern:   str,



        landsat_date_fmt: str = "%Y-%m-%d",

        modis_date_fmt:   str = "%Y%j",



        target_dates: Optional[List[int]] = None,



        lst_valid_min: float = 250.0,

        lst_valid_max: float = 340.0,



        harmoniz_val_thresh:       Tuple[float, float] = (0.97, 1.03),

        harmoniz_valid_coef_range: Tuple[float, float] = (0.80, 1.20),

        harmoniz_decayRatio:    float = 0.73,

        harmoniz_minPatchSize:  int   = 50,

        harmoniz_series_minVal: int   = 500,

        harmoniz_pair_minVal:   int   = 100,





        landsat_qa_dir:       Optional[str] = None,

        landsat_qa_pattern:   Optional[str] = None,

        landsat_bands_dir:    Optional[str] = None,

        landsat_bands_pattern:Optional[str] = None,



        modis_scale_factor: float = 1.0,





        modis_qc_dir:     Optional[str] = None,

        modis_qc_pattern: Optional[str] = None,



        period_days:   int   = 150,

        bSize:         int   = 20,

        step:          int   = 5,

        ROBOT_beta:    float = 1.0,

        ROBOT_lambda1: float = 3.0,

        ROBOT_thresh:  Tuple[float, float] = (0.95, 1.05),





        site_id:            Optional[str]                                = None,

        download_point:     Optional[Tuple[float, float]]               = None,

        download_buffer_km: Optional[float]                             = None,

        download_roi:       Optional[Tuple[float, float, float, float]] = None,

        download_start:     Optional[str]                               = None,

        download_end:       Optional[str]                               = None,

        download_max_cloud: float = 90.0,

        gee_project:        str   = "ee-sswaad06",







        loo_seasonal_n:     int   = 0,

    ):

        self.landsat_dir      = landsat_dir

        self.modis_dir        = modis_dir

        self.output_dir       = output_dir

        self.landsat_pattern  = landsat_pattern

        self.modis_pattern    = modis_pattern

        self.landsat_date_fmt = landsat_date_fmt

        self.modis_date_fmt   = modis_date_fmt

        self.target_dates     = target_dates

        self.lst_valid_min    = lst_valid_min

        self.lst_valid_max    = lst_valid_max



        self.harmoniz_val_thresh       = tuple(harmoniz_val_thresh)

        self.harmoniz_valid_coef_range = tuple(harmoniz_valid_coef_range)

        self.harmoniz_decayRatio    = harmoniz_decayRatio

        self.harmoniz_minPatchSize  = harmoniz_minPatchSize

        self.harmoniz_series_minVal = harmoniz_series_minVal

        self.harmoniz_pair_minVal   = harmoniz_pair_minVal

        self.landsat_qa_dir        = landsat_qa_dir

        self.landsat_qa_pattern    = landsat_qa_pattern

        self.landsat_bands_dir     = landsat_bands_dir

        self.landsat_bands_pattern = landsat_bands_pattern

        self.modis_scale_factor  = modis_scale_factor

        self.modis_qc_dir        = modis_qc_dir

        self.modis_qc_pattern    = modis_qc_pattern



        self.period_days   = period_days

        self.bSize         = bSize

        self.step          = step

        self.ROBOT_beta    = ROBOT_beta

        self.ROBOT_lambda1 = ROBOT_lambda1

        self.ROBOT_thresh  = list(ROBOT_thresh)



        self.site_id            = site_id

        self.download_point     = tuple(download_point) if download_point else None

        self.download_buffer_km = download_buffer_km

        self.download_roi       = tuple(download_roi)   if download_roi   else None

        self.download_start     = download_start

        self.download_end       = download_end

        self.download_max_cloud = download_max_cloud

        self.gee_project        = gee_project

        self.loo_seasonal_n     = loo_seasonal_n



    def __repr__(self) -> str:

        return (

            f"Config(\n"

            f"  landsat_dir      = {self.landsat_dir!r}\n"

            f"  modis_dir        = {self.modis_dir!r}\n"

            f"  output_dir       = {self.output_dir!r}\n"

            f"  landsat_pattern  = {self.landsat_pattern!r}  [{self.landsat_date_fmt}]\n"

            f"  modis_pattern    = {self.modis_pattern!r}  [{self.modis_date_fmt}]\n"

            f"  lst_valid        = [{self.lst_valid_min}, {self.lst_valid_max}] K\n"

            f"  modis_scale_factor = {self.modis_scale_factor}\n"

            f"  period_days      = {self.period_days}\n"

            f"  bSize / step     = {self.bSize} / {self.step}\n"

            f"  ROBOT_lambda1    = {self.ROBOT_lambda1},  beta = {self.ROBOT_beta}\n"

            f")"

        )













def _setup_logging(output_dir: str) -> logging.Logger:

    os.makedirs(output_dir, exist_ok=True)

    log_path = os.path.join(output_dir, "downscaling_v0.log")

    logger   = logging.getLogger("downscaling_v0")

    logger.setLevel(logging.INFO)

    if logger.handlers:

        logger.handlers.clear()

    fmt = logging.Formatter(

        "%(asctime)s  %(levelname)-8s  %(message)s", "%Y-%m-%d %H:%M:%S"

    )

    fh = logging.FileHandler(log_path, mode="w")

    fh.setFormatter(fmt)

    sh = logging.StreamHandler()

    sh.setFormatter(fmt)

    logger.addHandler(fh)

    logger.addHandler(sh)

    return logger













def _pattern_to_regex(pattern: str) -> re.Pattern:

    """
    Build a compiled regex from a user filename pattern.
    {date} is the only placeholder; everything else is a literal.

    Example:
        "Landsat_LST_{date}.tif"  →  re.compile(r"Landsat_LST_(?P<date>.+?)\.tif$")
    """

    escaped   = re.escape(pattern)

    regex_str = escaped.replace(r"\{date\}", r"(?P<date>.+?)")

    return re.compile(regex_str + r"$")





def discover_files(

    directory: str,

    pattern:   str,

    date_fmt:  str,

) -> Dict[int, str]:

    """
    Scan *directory* for files whose name matches *pattern* (with {date} placeholder).
    Parse the date string using *date_fmt* and return a dict of YYYYDDD → filepath.

    Parameters
    ----------
    directory : path to the folder to scan
    pattern   : e.g. "Landsat_LST_{date}.tif"
    date_fmt  : strftime format, e.g. "%Y-%m-%d" or "%Y%j"

    Returns
    -------
    dict[int, str]  {julian_date: absolute_filepath}
    """

    if not os.path.isdir(directory):

        raise NotADirectoryError(f"Directory not found: {directory!r}")



    regex   = _pattern_to_regex(pattern)

    matched: Dict[int, str] = {}



    for fname in sorted(os.listdir(directory)):

        m = regex.match(fname)

        if not m:

            continue

        date_str = m.group("date")

        try:

            dt     = datetime.strptime(date_str, date_fmt)

            julian = int(dt.strftime("%Y%j"))

            matched[julian] = os.path.join(directory, fname)

        except ValueError:

            continue



    return matched





def _julian_to_datetime(julian: int) -> datetime:

    return datetime.strptime(str(julian), "%Y%j")













def _read_reference_meta(filepath: str) -> dict:

    """
    Read rasterio metadata from a Landsat GeoTIFF.
    This defines the target grid (CRS, transform, H, W) for all other images.
    """

    with rasterio.open(filepath) as src:

        meta = src.meta.copy()

    meta.update(dtype="float32", count=1)

    return meta





def _resample_to_reference(

    src_path:     str,

    ref_meta:     dict,

    scale_factor: float = 1.0,

) -> np.ndarray:

    """
    Read a GeoTIFF, apply *scale_factor*, and reproject/resample to *ref_meta* grid.
    Uses bilinear resampling (appropriate for continuous LST values).

    The scale factor is applied BEFORE reprojection so that nodata pixels
    (raw value == 0 in uint16 MODIS) remain 0 and are caught by _make_mask.

    Parameters
    ----------
    src_path     : input GeoTIFF path
    ref_meta     : reference grid metadata (CRS, transform, height, width)
    scale_factor : multiply raw pixel values by this factor (0.02 for MOD11A1)

    Returns
    -------
    np.ndarray  shape [1, H, W]  float32
    """

    with rasterio.open(src_path) as src:

        raw = src.read(1).astype(np.float32)

        src_transform = src.transform

        src_crs       = src.crs

        file_nodata   = src.nodata





    scaled = raw * scale_factor





    if file_nodata is not None:

        scaled[raw == file_nodata] = np.nan

    else:



        scaled[raw == 0] = np.nan



    dst = np.full(

        (1, ref_meta["height"], ref_meta["width"]),

        fill_value=np.nan,

        dtype=np.float32,

    )

    reproject(

        source        = scaled,

        destination   = dst[0],

        src_transform = src_transform,

        src_crs       = src_crs,

        dst_transform = ref_meta["transform"],

        dst_crs       = ref_meta["crs"],

        resampling    = Resampling.bilinear,

        src_nodata    = np.nan,

        dst_nodata    = np.nan,

    )

    return dst





def _make_mask(data: np.ndarray, valid_min: float, valid_max: float) -> np.ndarray:

    """
    Build a boolean validity mask from LST pixel values.
    True  = valid / clear-sky pixel (finite value within physical LST range).
    False = cloud / fill / sensor error.

    Parameters
    ----------
    data : [1, H, W] float32 LST array in Kelvin
    Returns : [H, W] bool
    """

    return (

        np.isfinite(data[0])

        & (data[0] >= valid_min)

        & (data[0] <= valid_max)

    )





def load_all_data(

    landsat_files: Dict[int, str],

    modis_files:   Dict[int, str],

    ref_meta:      dict,

    config:        Config,

    logger:        logging.Logger,

) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    """
    Load all Landsat and MODIS images into memory.
    MODIS images are resampled to the Landsat reference grid on the fly.

    Returns
    -------
    dataMD  [N_modis,   1, H, W]  float32  MODIS LST  (invalid pixels → 0)
    Ddates  [N_modis]             int64    MODIS dates (YYYYDDD)
    dataLD  [N_landsat, 1, H, W]  float32  Landsat LST (invalid pixels → 0)
    Ldates  [N_landsat]           int64    Landsat dates (YYYYDDD)
    clrMD   [N_modis,   H, W]     bool     MODIS  validity mask
    clrLD   [N_landsat, H, W]     bool     Landsat validity mask
    """



    l_dates = sorted(landsat_files.keys())

    logger.info(f"  Loading {len(l_dates)} Landsat images ...")

    dataLD_list, clrLD_list = [], []



    for d in tqdm(l_dates, desc="  Landsat", unit="img", leave=False):

        with rasterio.open(landsat_files[d]) as src:

            arr = src.read(1).astype(np.float32)[np.newaxis]

        mask = _make_mask(arr, config.lst_valid_min, config.lst_valid_max)

        arr[0][~mask] = 0.0

        dataLD_list.append(arr)

        clrLD_list.append(mask)



    dataLD = np.stack(dataLD_list, axis=0)

    clrLD  = np.stack(clrLD_list,  axis=0)

    Ldates = np.array(l_dates, dtype=np.int64)

    pct    = clrLD.mean() * 100

    logger.info(f"    shape {dataLD.shape}   avg clear-sky {pct:.1f}%")





    m_dates = sorted(modis_files.keys())

    logger.info(f"  Loading and resampling {len(m_dates)} MODIS images ...")

    dataMD_list, clrMD_list = [], []



    for d in tqdm(m_dates, desc="  MODIS  ", unit="img", leave=False):

        arr  = _resample_to_reference(

            modis_files[d], ref_meta,

            scale_factor=config.modis_scale_factor,

        )

        mask = _make_mask(arr, config.lst_valid_min, config.lst_valid_max)

        arr[0][~mask] = 0.0

        dataMD_list.append(arr)

        clrMD_list.append(mask)



    dataMD = np.stack(dataMD_list, axis=0)

    clrMD  = np.stack(clrMD_list,  axis=0)

    Ddates = np.array(m_dates, dtype=np.int64)

    pct    = clrMD.mean() * 100

    logger.info(f"    shape {dataMD.shape}   avg clear-sky {pct:.1f}%")



    return dataMD, Ddates, dataLD, Ldates, clrMD, clrLD



































































def _ols_coef(x_vec: np.ndarray, y_vec: np.ndarray) -> float:

    """
    Scalar OLS regression coefficient:  coef = (X'X)^{-1} X'y  (single predictor).
    Returns 1.0 when the denominator is too small to be reliable.
    """

    denom = float(np.dot(x_vec, x_vec))

    return float(np.dot(x_vec, y_vec)) / denom if denom > 1e-8 else 1.0





def robot_harmonize(

    dataLD:        np.ndarray,

    clrLD:         np.ndarray,

    dataMD_calib:  np.ndarray,

    clrMD_calib:   np.ndarray,

    calib_dates:   np.ndarray,

    dataM_target:  np.ndarray,

    target_dates:  np.ndarray,

    config:        Config,

    logger:        logging.Logger,

) -> np.ndarray:

    """
    Harmonize *dataM_target* from MODIS scale to Landsat scale.

    Returns
    -------
    dataM_harmonized  [N_target, 1, H, W]  float32
    """

    Nd, Bc, H, W = dataLD.shape

    logger.info(

        f"  {Nd} calibration pairs,  {len(target_dates)} target images,  grid {H}×{W}"

    )





    lo_r, hi_r = config.harmoniz_val_thresh

    valLD = np.zeros((Nd, H, W), dtype=bool)

    for i in range(Nd):

        ratio    = dataLD[i, 0] / (dataMD_calib[i, 0] + 1e-6)

        valLD[i] = clrLD[i] & clrMD_calib[i] & (lo_r < ratio) & (ratio < hi_r)



    mean_valid = valLD.sum(axis=(1, 2)).mean()

    logger.info(f"  Average valid calibration pixels per image: {mean_valid:.0f}")

    if mean_valid < 10:

        logger.warning("  Very few valid pixels — harmonization coefficients may be unreliable.")





    bSize0   = max(H, W)

    decay    = config.harmoniz_decayRatio

    min_ps   = config.harmoniz_minPatchSize

    numIters = (

        1 if min_ps >= bSize0

        else max(1, int(math.ceil(math.log(min_ps / bSize0) / math.log(decay))))

    )



    lo_c, hi_c  = config.harmoniz_valid_coef_range

    dataMD_work = dataMD_calib.copy().astype(np.float32)









    coefM = np.ones((Bc, H, W), dtype=np.float32)

    bSize = bSize0



    for _ in range(numIters):

        R  = int(np.ceil((H - bSize) / bSize)) + 1

        C_ = int(np.ceil((W - bSize) / bSize)) + 1

        for r in range(R):

            for c in range(C_):

                r0 = min(r * bSize, H - bSize);  r1 = r0 + bSize

                c0 = min(c * bSize, W - bSize);  c1 = c0 + bSize



                pat_val = valLD[:, r0:r1, c0:c1]

                if pat_val.sum() < config.harmoniz_series_minVal:

                    continue



                for b in range(Bc):

                    m = pat_val.ravel()

                    y = dataLD[:,    b, r0:r1, c0:c1].ravel()[m]

                    x = dataMD_work[:, b, r0:r1, c0:c1].ravel()[m]

                    coef = _ols_coef(x, y)

                    if lo_c < coef < hi_c:

                        coefM[b, r0:r1, c0:c1]            *= coef

                        dataMD_work[:, b, r0:r1, c0:c1]   *= coef



        bSize = max(int(math.ceil(bSize * decay)), 1)









    coefM_Nd = np.ones((Nd, Bc, H, W), dtype=np.float32)



    for i in range(Nd):

        bSize = bSize0

        for _ in range(numIters):

            R  = int(np.ceil((H - bSize) / bSize)) + 1

            C_ = int(np.ceil((W - bSize) / bSize)) + 1

            for r in range(R):

                for c in range(C_):

                    r0 = min(r * bSize, H - bSize);  r1 = r0 + bSize

                    c0 = min(c * bSize, W - bSize);  c1 = c0 + bSize



                    pat_val = valLD[i, r0:r1, c0:c1]

                    if pat_val.sum() < config.harmoniz_pair_minVal:

                        continue



                    for b in range(Bc):

                        m = pat_val.ravel()

                        y = dataLD[i,     b, r0:r1, c0:c1].ravel()[m]

                        x = dataMD_work[i, b, r0:r1, c0:c1].ravel()[m]

                        coef = _ols_coef(x, y)

                        if lo_c < coef < hi_c:

                            coefM_Nd[i, b, r0:r1, c0:c1]       *= coef

                            dataMD_work[i, b, r0:r1, c0:c1]    *= coef



            bSize = max(int(math.ceil(bSize * decay)), 1)









    dataM_out = dataM_target.copy().astype(np.float32)

    N_target  = len(target_dates)



    for i in range(N_target):

        tgt = int(target_dates[i])



        if tgt in calib_dates:



            idx       = int(np.where(calib_dates == tgt)[0][0])

            coef_this = coefM * coefM_Nd[idx]



        else:

            left_d  = calib_dates[calib_dates < tgt]

            right_d = calib_dates[calib_dates > tgt]



            if len(left_d) == 0 and len(right_d) == 0:

                continue



            elif len(left_d) == 0:

                idx_r     = int(np.where(calib_dates == right_d[0])[0][0])

                coef_this = coefM * coefM_Nd[idx_r]



            elif len(right_d) == 0:

                idx_l     = int(np.where(calib_dates == left_d[-1])[0][0])

                coef_this = coefM * coefM_Nd[idx_l]



            else:



                idx_l = int(np.where(calib_dates == left_d[-1])[0][0])

                idx_r = int(np.where(calib_dates == right_d[0])[0][0])

                dif1  = np.sum((dataM_target[i] - dataMD_work[idx_l]) ** 2, axis=0) / 10000.0 + 1e-6

                dif2  = np.sum((dataM_target[i] - dataMD_work[idx_r]) ** 2, axis=0) / 10000.0 + 1e-6

                denom = dif1 + dif2

                coef_this = coefM * (

                    (dif2 / denom) * coefM_Nd[idx_l]

                    + (dif1 / denom) * coefM_Nd[idx_r]

                )



        dataM_out[i] *= coef_this





    win = 2

    if N_target > 2 * win:

        pad = np.pad(dataM_out, ((win, win), (0, 0), (0, 0), (0, 0)), mode="edge")

        for t in range(N_target):

            dataM_out[t] = pad[t: t + 2 * win + 1].mean(axis=0)



    logger.info("  Harmonization complete.")

    return dataM_out





































def _normC2(X: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float]]:

    """
    Normalize a column matrix X ∈ ℝ^{n_features × n_signals} for SPAMS.

    Returns
    -------
    X_norm : Fortran-order float64  (same shape as X)
    stats  : (im_min, im_max, divd)  — to normalize test vectors identically
    """

    im_min = float(np.mean(np.min(X, axis=0)))

    im_max = float(np.mean(np.max(X, axis=0)))

    rng    = (im_max - im_min) or 1e-6

    divd   = X.shape[0] * 100.0

    return (

        np.asfortranarray((X - im_min) / (rng + 1e-6) / divd, dtype=np.float64),

        (im_min, im_max, divd),

    )





def interpolate_landsat(

    target_date: int,

    Ldates:      np.ndarray,

    dataLD:      np.ndarray,

) -> np.ndarray:

    """
    Return a Landsat image for *target_date* by exact match or
    distance-weighted linear interpolation between the two nearest dates.

    Parameters
    ----------
    target_date : YYYYDDD int
    Ldates      : [N] int
    dataLD      : [N, 1, H, W]

    Returns
    -------
    [1, H, W] float32
    """

    if target_date in Ldates:

        return dataLD[Ldates == target_date][0].copy()



    before = Ldates[Ldates < target_date]

    after  = Ldates[Ldates > target_date]





    if len(before) == 0 or len(after) == 0:

        nearest = int(np.argmin(np.abs(Ldates - target_date)))

        return dataLD[nearest].copy()



    idx_b = int(np.where(Ldates == before[-1])[0][0])

    idx_a = int(np.where(Ldates == after[0])[0][0])

    d1    = target_date - int(before[-1])

    d2    = int(after[0]) - target_date

    total = d1 + d2

    w_b, w_a = d2 / total, d1 / total

    return (dataLD[idx_b] * w_b + dataLD[idx_a] * w_a).astype(dataLD.dtype)





def prepare_inputs(

    target_date:  int,

    Ddates:       np.ndarray,

    dataMD_harm:  np.ndarray,

    Ldates:       np.ndarray,

    dataLD:       np.ndarray,

    clrLD:        np.ndarray,

    clrMD:        np.ndarray,

    config:       Config,

) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    """
    Gather and mask the four tensors that ROBOT needs for one target date.

    Returns
    -------
    landsat_series  [N_pairs, 1, H, W]  historical Landsat (masked, invalid → 0)
    modis_series    [N_pairs, 1, H, W]  historical harmonized MODIS (masked)
    modis_predict   [1, H, W]           MODIS at target date
    landsat_prior   [1, H, W]           linearly interpolated Landsat at target date
    """

    if target_date not in Ddates:

        raise ValueError(

            f"Target date {target_date} not found in harmonized MODIS dates."

        )



    m_tgt         = int(np.where(Ddates == target_date)[0][0])

    modis_predict = dataMD_harm[m_tgt]

    landsat_prior = interpolate_landsat(target_date, Ldates, dataLD)





    lo = target_date - config.period_days

    hi = target_date + config.period_days

    l_in_win = np.where((Ldates >= lo) & (Ldates <= hi))[0]



    pairs = []

    for l_i in l_in_win:

        l_d     = int(Ldates[l_i])

        matches = np.where(Ddates == l_d)[0]

        if len(matches) > 0:

            pairs.append((int(l_i), int(matches[0])))



    if not pairs:

        raise ValueError(

            f"No Landsat-MODIS training pairs within ±{config.period_days} days "

            f"of target date {target_date}."

        )



    l_idx  = [p[0] for p in pairs]

    m_idx_ = [p[1] for p in pairs]



    ls_series = dataLD[l_idx].copy().astype(np.float32)

    md_series = dataMD_harm[m_idx_].copy().astype(np.float32)





    joint_mask = (clrLD[l_idx] & clrMD[m_idx_]).astype(bool)

    ls_series *= joint_mask[:, np.newaxis, :, :]

    md_series *= joint_mask[:, np.newaxis, :, :]



    return ls_series, md_series, modis_predict, landsat_prior





def _fill_invalid_pixels(arr: np.ndarray) -> np.ndarray:

    """
    Replace zero-coded invalid pixels with the per-image mean of valid pixels.

    MODIS/Landsat arrays use 0.0 to mark invalid pixels (clouds, fill, etc.).
    Leaving these zeros in the data poisons the _normC2 statistics: a single
    0 K pixel in a 20×20 patch drags im_min from ~290 K to ~0 K, inflating
    rng from ~5 K to ~290 K and making all LASSO coefficients meaningless.

    Parameters
    ----------
    arr : [N, 1, H, W]  or  [1, H, W]  float32/64

    Returns a copy with zeros replaced by the per-image (per-band) mean of
    positive pixels.  Images with no valid pixels are left unchanged.
    """

    out = arr.copy().astype(np.float32)

    if out.ndim == 4:

        for i in range(out.shape[0]):

            img   = out[i, 0]

            valid = img > 0

            if valid.any():

                img[~valid] = float(img[valid].mean())

    elif out.ndim == 3:

        for b in range(out.shape[0]):

            img   = out[b]

            valid = img > 0

            if valid.any():

                img[~valid] = float(img[valid].mean())

    return out





def robot_fuse(

    landsat_series: np.ndarray,

    modis_series:   np.ndarray,

    modis_predict:  np.ndarray,

    landsat_prior:  np.ndarray,

    config:         Config,

) -> np.ndarray:

    """
    Core ROBOT spatiotemporal fusion via sliding-window sparse coding (LASSO).

    Returns
    -------
    fused : [1, H, W]  float32   predicted 30 m LST at the target date.
            Pixels where modis_predict was invalid (== 0) are set to NaN.
    """

    num_series, num_band, H, W = landsat_series.shape

    bSize  = config.bSize

    step   = config.step

    beta   = config.ROBOT_beta

    thresh = config.ROBOT_thresh









    invalid_pred = (modis_predict[0] == 0)

    landsat_series = _fill_invalid_pixels(landsat_series)

    modis_series   = _fill_invalid_pixels(modis_series)

    modis_predict  = _fill_invalid_pixels(modis_predict)

    landsat_prior  = _fill_invalid_pixels(landsat_prior)



    R = int(np.ceil((H - bSize) / step)) + 1

    C = int(np.ceil((W - bSize) / step)) + 1



    output = np.zeros_like(landsat_prior, dtype=np.float32)

    count  = np.zeros((H, W), dtype=np.float32)



    spams_param = {

        "lambda1":    config.ROBOT_lambda1,

        "numThreads": -1,

        "mode":       0,

        "pos":        True,

    }



    for r in range(R):

        for c in range(C):



            r0 = min(r * step, H - bSize);  r1 = r0 + bSize

            c0 = min(c * step, W - bSize);  c1 = c0 + bSize

            ph = r1 - r0;  pw = c1 - c0



            pat_LD = landsat_series[:, :, r0:r1, c0:c1].astype(np.float32)

            pat_MD = modis_series  [:, :, r0:r1, c0:c1].astype(np.float32)

            pat_Lr = landsat_prior [:, r0:r1, c0:c1].astype(np.float32)

            pat_Mp = modis_predict [:, r0:r1, c0:c1].astype(np.float32)





            colFDo = pat_LD.reshape(num_series, -1).T

            colCDo = pat_MD.reshape(num_series, -1).T

            colFr  = pat_Lr.reshape(1, -1).T

            colCp  = pat_Mp.reshape(1, -1).T





            colFD, statsF = _normC2(colFDo)

            colCD, statsC = _normC2(colCDo)



            im_min, im_max, divd = statsC

            colCp_n = np.asfortranarray(

                (colCp - im_min) / (im_max - im_min + 1e-6) / divd, dtype=np.float64

            )

            im_min, im_max, divd = statsF

            colFr_n = np.asfortranarray(

                (colFr - im_min) / (im_max - im_min + 1e-6) / divd, dtype=np.float64

            )









            X = np.vstack([colCp_n, colFr_n * beta])

            D = np.vstack([colCD,   colFD   * beta])



            try:

                alpha   = spams.lasso(X, D, **spams_param)

                coefRes = np.array(alpha.todense())

            except Exception:



                output[:, r0:r1, c0:c1] += pat_Lr

                count[r0:r1, c0:c1]     += 1

                continue















            sum_coef = float(coefRes.sum())

            if sum_coef > 0.01:

                coefRes = coefRes / sum_coef

            else:



                output[:, r0:r1, c0:c1] += pat_Mp

                count[r0:r1, c0:c1]     += 1

                continue









            tmpFp = (colFDo @ coefRes).T.reshape(-1, num_band, ph, pw)

            tmpCp = (colCDo @ coefRes).T.reshape(-1, num_band, ph, pw)

            tmpFp = tmpFp + (pat_Mp - tmpCp)





            output[:, r0:r1, c0:c1] += np.clip(tmpFp[0], 250.0, 370.0)

            count[r0:r1, c0:c1]     += 1





    output /= (count[np.newaxis] + 1e-6)







    if invalid_pred.any():

        output[0][invalid_pred] = np.nan



    return output













def save_geotiff(data: np.ndarray, ref_meta: dict, filepath: str) -> None:

    """
    Write *data* [1, H, W] float32 as a LZW-compressed GeoTIFF,
    inheriting CRS and transform from *ref_meta*.
    """

    meta = ref_meta.copy()

    meta.update(driver="GTiff", dtype="float32", count=1, compress="lzw")

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    with rasterio.open(filepath, "w", **meta) as dst:

        dst.write(data.astype(np.float32))













def run_downscaling(config: Config) -> None:

    """
    Execute the full LST downscaling pipeline.

    Parameters
    ----------
    config : Config  — all paths, patterns, and algorithm parameters
    """

    logger = _setup_logging(config.output_dir)

    logger.info("=" * 65)

    logger.info("  LST Downscaling  v1")

    logger.info("=" * 65)

    logger.info(str(config))





    logger.info("\n[Stage 1]  Discovering files ...")

    landsat_files = discover_files(

        config.landsat_dir, config.landsat_pattern, config.landsat_date_fmt

    )

    modis_files = discover_files(

        config.modis_dir, config.modis_pattern, config.modis_date_fmt

    )

    logger.info(f"  Landsat : {len(landsat_files)} files")

    logger.info(f"  MODIS   : {len(modis_files)} files")



    if not landsat_files:

        logger.error("No Landsat files found — check directory and pattern.  Aborting.")

        return

    if not modis_files:

        logger.error("No MODIS files found — check directory and pattern.  Aborting.")

        return



    common = set(landsat_files) & set(modis_files)

    logger.info(f"  Common dates (calib pairs): {len(common)}")

    if len(common) < 2:

        logger.warning("Fewer than 2 common dates — harmonization will be very limited.")





    logger.info("\n[Stage 2]  Loading and preprocessing data ...")

    ref_meta = _read_reference_meta(landsat_files[sorted(landsat_files)[0]])

    logger.info(

        f"  Reference grid: {ref_meta['width']}×{ref_meta['height']} px  "

        f"CRS={ref_meta['crs']}"

    )



    dataMD, Ddates, dataLD, Ldates, clrMD, clrLD = load_all_data(

        landsat_files, modis_files, ref_meta, config, logger

    )





    logger.info("\n[Stage 3]  Harmonizing MODIS to Landsat spectral scale ...")

    common_dates = np.array(sorted(common), dtype=np.int64)

    l_calib_idx  = [int(np.where(Ldates == d)[0][0]) for d in common_dates]

    m_calib_idx  = [int(np.where(Ddates == d)[0][0]) for d in common_dates]



    dataMD_harm = robot_harmonize(

        dataLD        = dataLD[l_calib_idx],

        clrLD         = clrLD[l_calib_idx],

        dataMD_calib  = dataMD[m_calib_idx],

        clrMD_calib   = clrMD[m_calib_idx],

        calib_dates   = common_dates,

        dataM_target  = dataMD,

        target_dates  = Ddates,

        config        = config,

        logger        = logger,

    )

    del dataMD;  gc.collect()





    logger.info("\n[Stage 4]  ROBOT Fusion ...")

    out_dir = os.path.join(config.output_dir, "fused")

    os.makedirs(out_dir, exist_ok=True)



    target_dates = (

        config.target_dates if config.target_dates is not None

        else list(map(int, Ddates))

    )

    logger.info(f"  Target dates: {len(target_dates)}")



    n_ok, n_skip = 0, 0

    for target in tqdm(target_dates, desc="  Fusing", unit="date"):

        date_str = _julian_to_datetime(target).strftime("%Y-%m-%d")

        out_path = os.path.join(out_dir, f"LST_downscaled_{date_str}.tif")



        if os.path.exists(out_path):

            logger.info(f"  [skip]  {date_str}  (already exists)")

            n_skip += 1

            continue



        try:

            ls_series, md_series, md_predict, ls_prior = prepare_inputs(

                target_date = target,

                Ddates      = Ddates,

                dataMD_harm = dataMD_harm,

                Ldates      = Ldates,

                dataLD      = dataLD,

                clrLD       = clrLD,

                clrMD       = clrMD,

                config      = config,

            )

            fused = robot_fuse(ls_series, md_series, md_predict, ls_prior, config)

            save_geotiff(fused, ref_meta, out_path)

            logger.info(f"  [ok]    {date_str}  →  {out_path}")

            n_ok += 1



        except ValueError as exc:

            logger.warning(f"  [skip]  {date_str} — {exc}")

            n_skip += 1

        except Exception as exc:

            logger.error(f"  [fail]  {date_str} — {exc}")

            n_skip += 1



        gc.collect()



    logger.info(

        f"\nFinished.  {n_ok} images produced,  {n_skip} skipped / failed."

    )

    logger.info(f"Outputs saved in: {out_dir}")













def _build_parser() -> argparse.ArgumentParser:

    p = argparse.ArgumentParser(

        prog        = "downscaling_lst_v1",

        description = (

            "ROBOT LST Downscaling v1 — fuses Landsat 30 m and MODIS/S3 1 km LST "

            "to produce 30 m daily LST."

        ),

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    req = p.add_argument_group("required — paths")

    req.add_argument("--landsat-dir",     required=True)

    req.add_argument("--modis-dir",       required=True)

    req.add_argument("--output-dir",      required=True)



    nam = p.add_argument_group("required — naming patterns")

    nam.add_argument("--landsat-pattern", required=True,

                     help="e.g. 'Landsat_LST_{date}.tif'")

    nam.add_argument("--modis-pattern",   required=True,

                     help="e.g. 'MOD11A1_LST_{date}.tif'")

    nam.add_argument("--landsat-date-fmt", default="%Y-%m-%d")

    nam.add_argument("--modis-date-fmt",   default="%Y%j")



    lst = p.add_argument_group("LST validity (Kelvin)")

    lst.add_argument("--lst-min", type=float, default=250.0)

    lst.add_argument("--lst-max", type=float, default=340.0)

    lst.add_argument(

        "--modis-scale", type=float, default=1.0,

        help="Multiply raw MODIS pixel values by this factor to get Kelvin. "

             "Use 0.02 for MOD11A1 raw uint16. Use 1.0 if already in Kelvin.",

    )



    har = p.add_argument_group("harmonization")

    har.add_argument("--harm-val-thresh",  type=float, nargs=2,

                     default=[0.97, 1.03], metavar=("LO", "HI"))

    har.add_argument("--harm-series-min",  type=int,   default=500)

    har.add_argument("--harm-pair-min",    type=int,   default=100)



    fus = p.add_argument_group("fusion")

    fus.add_argument("--period-days",  type=int,   default=150)

    fus.add_argument("--bsize",        type=int,   default=20)

    fus.add_argument("--step",         type=int,   default=5)

    fus.add_argument("--beta",         type=float, default=1.0)

    fus.add_argument("--lambda1",      type=float, default=3.0)



    p.add_argument(

        "--target-dates", nargs="*", default=None, metavar="YYYYDDD",

        help="Specific Julian dates to process. Omit to process all MODIS dates.",

    )

    return p





def main() -> None:

    args   = _build_parser().parse_args()

    config = Config(

        landsat_dir      = args.landsat_dir,

        modis_dir        = args.modis_dir,

        output_dir       = args.output_dir,

        landsat_pattern  = args.landsat_pattern,

        modis_pattern    = args.modis_pattern,

        landsat_date_fmt = args.landsat_date_fmt,

        modis_date_fmt   = args.modis_date_fmt,

        target_dates     = [int(d) for d in args.target_dates] if args.target_dates else None,

        lst_valid_min       = args.lst_min,

        lst_valid_max       = args.lst_max,

        modis_scale_factor  = args.modis_scale,

        harmoniz_val_thresh = tuple(args.harm_val_thresh),

        harmoniz_series_minVal = args.harm_series_min,

        harmoniz_pair_minVal   = args.harm_pair_min,

        period_days      = args.period_days,

        bSize            = args.bsize,

        step             = args.step,

        ROBOT_beta       = args.beta,

        ROBOT_lambda1    = args.lambda1,

    )

    run_downscaling(config)





if __name__ == "__main__":

    main()

