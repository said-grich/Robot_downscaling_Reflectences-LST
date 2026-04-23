

"""
pipeline.py

Single entry point: runs the full LST downscaling v0 pipeline in the correct order.

STAGES

  0  Data Preparation — scale MODIS DN→K, resample to Landsat grid,
                         phase-cross-correlation co-registration, quality report
                         save  output/data_prep/3_aligned/
  1  Preprocessing    — cloud masking, physical range, Z-score filter
                         save  output/cleaned/*.npy + cleaning_report.csv
  2  Harmonization    — align MODIS radiometric scale to Landsat (multi-scale OLS)
  3  Fusion           — ROBOT spatiotemporal fusion → every MODIS date
                         save  output/fused/LST_downscaled_YYYY-MM-DD.tif
  4  LOO Validation   — leave-one-out accuracy assessment on Landsat dates
                         save  output/loo/loo_metrics.csv

USAGE

  #  Recommended: fix PROJ paths via run.sh
  ./run.sh --sites lghaba

  #  Mode-based (controls which stages run)
  python pipeline.py --sites lghaba --mode full         # download + all stages
  python pipeline.py --sites lghaba --mode download     # GEE download only
  python pipeline.py --sites lghaba --mode process      # all stages, no download
  python pipeline.py --sites lghaba --mode preprocess   # Stages 0-1 only
  python pipeline.py --sites lghaba --mode fuse         # Stages 2-3 only
  python pipeline.py --sites lghaba --mode validate     # Stage 4 (LOO) only
  python pipeline.py --sites lghaba --mode resume       # skip completed stages

  #  Fine-grained (legacy) flags
  python pipeline.py --sites lghaba --skip-dataprep     # reuse aligned MODIS
  python pipeline.py --sites lghaba --skip-preprocess   # reuse cleaned/*.npy
  python pipeline.py --sites lghaba --skip-loo
  python pipeline.py --sites lghaba --only-dataprep     # stop after stage 0
  python pipeline.py --sites lghaba --no-effolki        # PCC only, skip EFolki

NOTE

  loo_validation.ipynb runs the same LOO logic interactively with plots.
  Open it in Jupyter after this script has completed at least stages 0-2.
"""



from __future__ import annotations



import os

import sys























def _fix_proj_paths() -> None:

    """
    Point PROJ_LIB / GDAL_DATA at rasterio's own bundled data directories.

    WHY rasterio's bundled path instead of $CONDA_PREFIX/share/proj:
      The conda env's share/proj/proj.db may have an old DATABASE.LAYOUT.VERSION
      that the linked PROJ binary rejects ("VERSION.MINOR = 2 whereas >= 3 expected").
      rasterio ships its own proj_data/ that is guaranteed to match its linked PROJ.
    """

    import importlib.util





    proj_dir = ""

    spec = importlib.util.find_spec("rasterio")

    if spec and spec.origin:

        candidate = os.path.join(os.path.dirname(spec.origin), "proj_data")

        if os.path.isdir(candidate):

            proj_dir = candidate



    if proj_dir:

        os.environ["PROJ_LIB"]  = proj_dir

        os.environ["PROJ_DATA"] = proj_dir

    else:





        for var in ("PROJ_LIB", "PROJ_DATA"):

            os.environ.pop(var, None)





    gdal_dir = ""

    if spec and spec.origin:

        candidate = os.path.join(os.path.dirname(spec.origin), "gdal_data")

        if os.path.isdir(candidate):

            gdal_dir = candidate

    if not gdal_dir:

        conda_prefix = os.environ.get("CONDA_PREFIX", "")

        candidate = os.path.join(conda_prefix, "share", "gdal")

        if os.path.isdir(candidate):

            gdal_dir = candidate

    if gdal_dir:

        os.environ["GDAL_DATA"] = gdal_dir





    os.environ.setdefault("AWS_NO_SIGN_REQUEST",          "YES")

    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

    os.environ.setdefault("GTIFF_SRS_SOURCE",             "EPSG")

    os.environ.setdefault("CPL_LOG",                      "/dev/null")



_fix_proj_paths()





import gc

import csv

import logging

import argparse

import traceback

from datetime import datetime

from typing import List, Optional



import numpy as np

from tqdm import tqdm





sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))



from run import SITES, _build_config

from data_preparation import prepare_data

from preprocessing import preprocess_for_fusion

from downscaling_lst_v0 import (

    Config,

    _setup_logging,

    _read_reference_meta,

    _julian_to_datetime,

    robot_harmonize,

    prepare_inputs,

    robot_fuse,

    save_geotiff,

)













def _load_cleaned(config: Config, logger: logging.Logger) -> dict:

    """
    Load previously saved cleaned arrays from output_dir/cleaned/.
    Returns a dict with the same keys as preprocess_for_fusion().
    """

    clean_dir = os.path.join(config.output_dir, "cleaned")

    required  = [

        "dataLD_clean.npy", "clrLD.npy", "Ldates.npy",

        "dataMD_clean.npy", "clrMD.npy", "Ddates.npy",

    ]

    for f in required:

        p = os.path.join(clean_dir, f)

        if not os.path.exists(p):

            raise FileNotFoundError(

                f"Cleaned file not found: {p}\n"

                f"Run without --skip-preprocess first."

            )



    def _l(fname):

        arr = np.load(os.path.join(clean_dir, fname))

        logger.info(f"  Loaded {fname:30s}  shape={arr.shape}")

        return arr



    dataLD_3d = _l("dataLD_clean.npy")

    clrLD     = _l("clrLD.npy")

    Ldates    = _l("Ldates.npy")

    dataMD_3d = _l("dataMD_clean.npy")

    clrMD     = _l("clrMD.npy")

    Ddates    = _l("Ddates.npy")





    from downscaling_lst_v0 import discover_files

    landsat_files = discover_files(

        config.landsat_dir, config.landsat_pattern, config.landsat_date_fmt

    )

    ref_path = sorted(landsat_files.values())[0]

    ref_meta = _read_reference_meta(ref_path)





    dataLD = np.where(clrLD, dataLD_3d, 0.0)[:, np.newaxis].astype(np.float32)

    dataMD = np.where(clrMD, dataMD_3d, 0.0)[:, np.newaxis].astype(np.float32)



    return dict(

        dataLD   = dataLD,

        clrLD    = clrLD,

        Ldates   = Ldates,

        dataMD   = dataMD,

        clrMD    = clrMD,

        Ddates   = Ddates,

        ref_meta = ref_meta,

    )













def _lst_harmonize(

    dataLD:   np.ndarray,

    clrLD:    np.ndarray,

    Ldates:   np.ndarray,

    dataMD:   np.ndarray,

    clrMD:    np.ndarray,

    Ddates:   np.ndarray,

    logger:   logging.Logger,

) -> np.ndarray:

    """
    LST-specific harmonization: per-date additive offset + linear interpolation.

    WHY NOT robot_harmonize FOR LST
    --------------------------------
    robot_harmonize uses a multiplicative multi-scale OLS designed for
    surface reflectance (values in 0–1).  For LST in Kelvin (~293–320 K),
    overlapping patches cause the coefficient to be applied many times to the
    same pixel; a coefficient of 0.993 applied 13 times = 0.993^13 × 293 K
    → −25 K artifact.  The multiplicative approach is numerically unstable
    for high-valued absolute temperatures.

    WHAT THIS FUNCTION DOES
    -----------------------
    For each common (Landsat + MODIS) date:
        bias[d] = mean(LS[d] − MODIS[d])   at valid pixels

    For non-common MODIS dates: linearly interpolate bias between nearest
    calibration dates (clamp to boundary — no extrapolation).

    Apply: dataMD_harm[t] = dataMD[t] + bias[t]  (valid pixels only)

    This corrects the systematic mean offset between MODIS and Landsat LST
    that arises from different viewing angles, atmospheric corrections, and
    emissivity assumptions, without amplifying or distorting spatial patterns.

    Returns
    -------
    dataMD_harm  [N_md, 1, H, W]  float32
    """

    common_dates = sorted(set(Ldates.tolist()) & set(Ddates.tolist()))



    biases: dict = {}

    logger.info(f"  LST harmonization on {len(common_dates)} calibration dates:")



    for d in common_dates:

        l_i = int(np.where(Ldates == d)[0][0])

        m_i = int(np.where(Ddates == d)[0][0])

        mask = clrLD[l_i] & clrMD[m_i]

        if int(mask.sum()) >= 10:

            diff = dataLD[l_i, 0][mask].mean() - dataMD[m_i, 0][mask].mean()

            biases[d] = float(diff)

            logger.info(

                f"    {d}  LS={dataLD[l_i,0][mask].mean():.2f} K  "

                f"MODIS={dataMD[m_i,0][mask].mean():.2f} K  "

                f"bias={diff:+.3f} K"

            )

        else:

            logger.warning(f"    {d}  too few valid pixels — skipped")



    if not biases:

        logger.warning("  No calibration dates — harmonization skipped (bias=0)")

        return dataMD.copy().astype(np.float32)



    calib_sorted = sorted(biases.keys())



    dataMD_harm = dataMD.copy().astype(np.float32)

    for t_i in range(len(Ddates)):

        t = int(Ddates[t_i])



        if t in biases:

            bias = biases[t]

        elif t < calib_sorted[0]:

            bias = biases[calib_sorted[0]]

        elif t > calib_sorted[-1]:

            bias = biases[calib_sorted[-1]]

        else:

            bias = biases[calib_sorted[0]]

            for i in range(len(calib_sorted) - 1):

                d1, d2 = calib_sorted[i], calib_sorted[i + 1]

                if d1 <= t <= d2:

                    frac = (t - d1) / (d2 - d1)

                    bias = biases[d1] + frac * (biases[d2] - biases[d1])

                    break





        valid = clrMD[t_i]

        dataMD_harm[t_i, 0][valid] = dataMD[t_i, 0][valid] + bias





    mean_bias = float(np.mean(list(biases.values())))

    logger.info(

        f"  Mean calibration bias: {mean_bias:+.3f} K  "

        f"(min={min(biases.values()):+.3f}  max={max(biases.values()):+.3f})"

    )

    logger.info("  LST harmonization complete.")

    return dataMD_harm













def _run_harmonize_fuse(

    config:  Config,

    arrays:  dict,

    logger:  logging.Logger,

) -> None:

    """
    Run harmonization (Stage 2) then ROBOT fusion (Stage 3) using pre-loaded
    clean arrays.  Writes GeoTIFFs to  output_dir/fused/.
    """

    dataLD   = arrays["dataLD"]

    clrLD    = arrays["clrLD"]

    Ldates   = arrays["Ldates"]

    dataMD   = arrays["dataMD"]

    clrMD    = arrays["clrMD"]

    Ddates   = arrays["Ddates"]

    ref_meta = arrays["ref_meta"]





    logger.info("")

    logger.info("=" * 65)

    logger.info("  [Stage 2]  Harmonizing MODIS to Landsat spectral scale ...")

    logger.info("=" * 65)



    common_dates = sorted(set(Ldates.tolist()) & set(Ddates.tolist()))

    logger.info(f"  Common calibration dates: {len(common_dates)}")

    if len(common_dates) == 0:

        raise RuntimeError(

            "No common dates between Landsat and MODIS — harmonization impossible."

        )

    if len(common_dates) < 2:

        logger.warning("  Fewer than 2 common dates — harmonization bias may be weak.")



    dataMD_harm = _lst_harmonize(

        dataLD  = dataLD,

        clrLD   = clrLD,

        Ldates  = Ldates,

        dataMD  = dataMD,

        clrMD   = clrMD,

        Ddates  = Ddates,

        logger  = logger,

    )

    del dataMD;  gc.collect()





    clrMD_harm = clrMD.copy()





    logger.info("")

    logger.info("=" * 65)

    logger.info("  [Stage 3]  ROBOT Fusion ...")

    logger.info("=" * 65)



    out_dir = os.path.join(config.output_dir, "fused")

    os.makedirs(out_dir, exist_ok=True)



    target_dates = (

        list(map(int, config.target_dates))

        if config.target_dates is not None

        else list(map(int, Ddates))

    )

    logger.info(f"  Target dates: {len(target_dates)}")



    n_ok = n_skip = n_fail = 0



    for target in tqdm(target_dates, desc="  Fusing", unit="date"):

        date_str = _julian_to_datetime(target).strftime("%Y-%m-%d")

        out_path = os.path.join(out_dir, f"LST_downscaled_{date_str}.tif")



        if os.path.exists(out_path):

            logger.info(f"  [skip]  {date_str}  (already exists)")

            n_skip += 1

            continue



        try:

            ls_series, md_series, md_predict, ls_prior = prepare_inputs(

                target_date  = target,

                Ddates       = Ddates,

                dataMD_harm  = dataMD_harm,

                Ldates       = Ldates,

                dataLD       = dataLD,

                clrLD        = clrLD,

                clrMD        = clrMD_harm,

                config       = config,

            )

            fused = robot_fuse(ls_series, md_series, md_predict, ls_prior, config)

            save_geotiff(fused, ref_meta, out_path)

            n_ok += 1



        except ValueError as exc:

            logger.warning(f"  [skip]  {date_str} — {exc}")

            n_skip += 1

        except Exception as exc:

            logger.error(f"  [fail]  {date_str} — {exc}")

            n_fail += 1



        gc.collect()



    logger.info(

        f"\n  Fusion done.  "

        f"{n_ok} produced,  {n_skip} skipped,  {n_fail} failed."

    )





    arrays["dataMD_harm"]  = dataMD_harm

    arrays["clrMD_harm"]   = clrMD_harm

    arrays["common_dates"] = common_dates













def _select_seasonal_indices(

    Ldates:       np.ndarray,

    clrLD:        np.ndarray,

    n_per_season: int = 2,

) -> list:

    """
    For every (year, season) present in Ldates, keep the n_per_season images
    with the most valid (cloud-free) pixels.

    Seasons by calendar month

      winter : Dec, Jan, Feb   (Dec is attributed to the *next* calendar year
                                so Dec-2016 belongs to winter-2017)
      spring : Mar, Apr, May
      summer : Jun, Jul, Aug
      fall   : Sep, Oct, Nov

    Returns a sorted list of integer indices into Ldates / clrLD.
    """

    SEASONS = {

        "winter": {12, 1, 2},

        "spring": {3, 4, 5},

        "summer": {6, 7, 8},

        "fall":   {9, 10, 11},

    }



    from collections import defaultdict



    groups: dict = defaultdict(list)



    for i, d in enumerate(Ldates):

        dt = _julian_to_datetime(int(d))

        m, y = dt.month, dt.year

        for season_name, months in SEASONS.items():

            if m in months:



                season_year = y + 1 if (season_name == "winter" and m == 12) else y

                n_clear = int(clrLD[i].sum())

                groups[(season_year, season_name)].append((n_clear, i))

                break



    selected: list = []

    for (sy, sn), items in sorted(groups.items()):

        top = sorted(items, reverse=True)[:n_per_season]

        selected.extend(idx for _, idx in top)



    return sorted(set(selected))





def _compute_metrics(pred: np.ndarray, obs: np.ndarray) -> dict:

    diff   = pred - obs

    rmse   = float(np.sqrt(np.mean(diff ** 2)))

    mae    = float(np.mean(np.abs(diff)))

    bias   = float(np.mean(diff))

    ss_res = float(np.sum(diff ** 2))

    ss_tot = float(np.sum((obs - obs.mean()) ** 2))

    r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else float("nan")

    return dict(rmse=rmse, mae=mae, bias=bias, r2=r2, n=len(obs))





def _run_loo(

    config:  Config,

    arrays:  dict,

    logger:  logging.Logger,

) -> None:

    """
    Stage 4: leave-one-out validation using harmonized MODIS.
    Writes  output_dir/loo/loo_metrics.csv.
    """

    logger.info("")

    logger.info("=" * 65)

    logger.info("  [Stage 4]  Leave-One-Out Validation ...")

    logger.info("=" * 65)



    from downscaling_lst_v1 import interpolate_landsat



    dataLD      = arrays["dataLD"]

    clrLD       = arrays["clrLD"]

    Ldates      = arrays["Ldates"]

    dataMD_harm = arrays.get("dataMD_harm")

    clrMD_harm  = arrays.get("clrMD_harm")

    Ddates      = arrays["Ddates"]



    if dataMD_harm is None:

        logger.error(

            "  Harmonized MODIS not available — run Stage 2+3 first "

            "(do not use --skip-fusion together with LOO)."

        )

        return



    N_ld    = len(Ldates)

    H, W    = dataLD.shape[2], dataLD.shape[3]

    dataLD_3d = dataLD[:, 0]



    loo_dir = os.path.join(config.output_dir, "loo")

    os.makedirs(loo_dir, exist_ok=True)





    n_per_season = getattr(config, "loo_seasonal_n", 0)

    if n_per_season > 0:

        loo_indices = _select_seasonal_indices(Ldates, clrLD, n_per_season)

        logger.info(

            f"  Seasonal LOO: {n_per_season} images/season × 4 seasons "

            f"→ {len(loo_indices)} folds selected from {N_ld} Landsat dates"

        )

        for idx in loo_indices:

            dt = _julian_to_datetime(int(Ldates[idx]))

            logger.info(f"    [{idx:3d}]  {dt.strftime('%Y-%m-%d')}  "

                        f"clear_px={int(clrLD[idx].sum())}")

    else:

        loo_indices = list(range(N_ld))

        logger.info(f"  LOO: all {N_ld} Landsat dates used as folds")



    results = []



    for i in tqdm(loo_indices, desc="  LOO", unit="fold"):

        held_date  = int(Ldates[i])

        train_idx  = [j for j in range(N_ld) if j != i]

        ld_train   = dataLD[train_idx]

        Ltrain     = Ldates[train_idx]





        diff_days  = np.abs(Ddates.astype(np.int64) - held_date)

        md_pred_i  = int(np.argmin(diff_days))

        md_predict = dataMD_harm[md_pred_i]

        logger.info(

            f"  Fold {i+1}/{N_ld}  held={held_date}  "

            f"MODIS-predict={Ddates[md_pred_i]}  Δ={diff_days[md_pred_i]} days"

        )





        md_train_list = []

        for j in train_idx:

            dd = np.abs(Ddates.astype(np.int64) - int(Ldates[j]))

            md_train_list.append(dataMD_harm[int(np.argmin(dd))])

        md_train = np.stack(md_train_list, axis=0)





        ld_prior = interpolate_landsat(held_date, Ltrain, ld_train)





        clr_md_tr = np.stack(

            [clrMD_harm[int(np.argmin(np.abs(Ddates.astype(np.int64) - int(Ldates[j]))))]

             for j in train_idx],

            axis=0,

        )

        clr_ld_tr = clrLD[train_idx]





        joint = (clr_ld_tr & clr_md_tr).astype(bool)

        ld_train  = ld_train.copy();  ld_train  *= joint[:, np.newaxis]

        md_train  = md_train.copy();  md_train  *= joint[:, np.newaxis]



        try:

            predicted = robot_fuse(

                landsat_series = ld_train,

                modis_series   = md_train,

                modis_predict  = md_predict,

                landsat_prior  = ld_prior,

                config         = config,

            )

        except Exception as exc:

            logger.warning(f"    FAILED: {exc}")

            results.append(dict(

                date=held_date, rmse=float("nan"), mae=float("nan"),

                bias=float("nan"), r2=float("nan"), n=0, error=str(exc),

            ))

            continue



        pred_2d   = predicted[0]

        obs_2d    = dataLD_3d[i]

        eval_mask = clrLD[i] & np.isfinite(pred_2d) & (dataLD[i, 0] > 0)



        if int(eval_mask.sum()) < 10:

            logger.warning(f"    Too few valid pixels ({eval_mask.sum()}) — skipping metrics")

            results.append(dict(

                date=held_date, rmse=float("nan"), mae=float("nan"),

                bias=float("nan"), r2=float("nan"), n=int(eval_mask.sum()),

            ))

            continue



        m = _compute_metrics(pred_2d[eval_mask], obs_2d[eval_mask])

        m["date"] = held_date

        results.append(m)

        logger.info(

            f"    RMSE={m['rmse']:.3f} K  MAE={m['mae']:.3f} K  "

            f"Bias={m['bias']:.3f} K  R²={m['r2']:.4f}  n={m['n']}"

        )





    csv_path = os.path.join(loo_dir, "loo_metrics.csv")

    if results:

        fieldnames = [k for k in results[0].keys()]

        with open(csv_path, "w", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=fieldnames)

            writer.writeheader()

            writer.writerows(results)

        logger.info(f"\n  LOO metrics saved → {csv_path}")





    valid = [r for r in results if r.get("rmse") == r.get("rmse")]

    if valid:

        logger.info(

            f"\n  LOO summary ({len(valid)}/{N_ld} folds):\n"

            f"    Mean RMSE : {np.mean([r['rmse'] for r in valid]):.3f} K\n"

            f"    Mean MAE  : {np.mean([r['mae']  for r in valid]):.3f} K\n"

            f"    Mean Bias : {np.mean([r['bias'] for r in valid]):.3f} K\n"

            f"    Mean R²   : {np.mean([r['r2']   for r in valid]):.4f}\n"

            f"  Targets     :  RMSE < 2 K  |  MAE < 1.5 K  |  R² > 0.90"

        )

    logger.info(

        "\n  Open loo_validation.ipynb for interactive scatter plots and error maps."

    )

































MODES = {

    "full":       "Download + full processing pipeline (end-to-end from scratch)",

    "download":   "GEE data download only  — no processing",

    "process":    "Full processing on existing data  — no download",

    "preprocess": "Data preparation + cleaning only (Stages 0-1)",

    "fuse":       "Harmonization + fusion only (Stages 2-3, requires cleaned arrays)",

    "validate":   "LOO validation only (Stage 4, requires fused/harmonized data)",

    "resume":     "Auto-detect completed stages and run only what is missing",

}





def _detect_completed(config: Config) -> dict:

    """
    Check which stages have already produced output files.
    Used by --mode resume to skip completed work.
    """

    out = config.output_dir

    preprocess_done = os.path.isfile(os.path.join(out, "cleaned", "dataLD_clean.npy"))

    fuse_done = (

        os.path.isdir(os.path.join(out, "fused")) and

        any(f.endswith(".tif")

            for f in os.listdir(os.path.join(out, "fused")))

    ) if os.path.isdir(os.path.join(out, "fused")) else False

    validate_done = os.path.isfile(os.path.join(out, "loo", "loo_metrics.csv"))

    return dict(preprocess=preprocess_done, fuse=fuse_done, validate=validate_done)





def _mode_flags(mode: str, config: Config) -> dict:

    """
    Translate a mode name into the individual run_site flag dict.
    Returns kwargs that run_site understands.
    """

    if mode == "full":

        return dict(run_download=True,  skip_dataprep=False, skip_preprocess=False,

                    skip_fusion=False,  skip_loo=False,

                    only_download=False, only_preprocess=False, only_dataprep=False)



    if mode == "download":

        return dict(run_download=True,  skip_dataprep=True,  skip_preprocess=True,

                    skip_fusion=True,   skip_loo=True,

                    only_download=True, only_preprocess=False, only_dataprep=False)



    if mode == "process":

        return dict(run_download=False, skip_dataprep=False, skip_preprocess=False,

                    skip_fusion=False,  skip_loo=False,

                    only_download=False, only_preprocess=False, only_dataprep=False)



    if mode == "preprocess":

        return dict(run_download=False, skip_dataprep=False, skip_preprocess=False,

                    skip_fusion=True,   skip_loo=True,

                    only_download=False, only_preprocess=True, only_dataprep=False)



    if mode == "fuse":

        return dict(run_download=False, skip_dataprep=True,  skip_preprocess=True,

                    skip_fusion=False,  skip_loo=True,

                    only_download=False, only_preprocess=False, only_dataprep=False)



    if mode == "validate":

        return dict(run_download=False, skip_dataprep=True,  skip_preprocess=True,

                    skip_fusion=True,   skip_loo=False,

                    only_download=False, only_preprocess=False, only_dataprep=False)



    if mode == "resume":

        done = _detect_completed(config)

        return dict(

            run_download     = False,

            skip_dataprep    = done["preprocess"],

            skip_preprocess  = done["preprocess"],

            skip_fusion      = done["fuse"],

            skip_loo         = done["validate"],

            only_download    = False,

            only_preprocess  = False,

            only_dataprep    = False,

        )



    raise ValueError(

        f"Unknown mode {mode!r}.  Valid modes: {list(MODES.keys())}"

    )













def _run_download(config: Config, logger: logging.Logger) -> None:

    """
    Stage -1: Download Landsat 8/9 + MODIS data from Google Earth Engine.
    After download, updates config.landsat_dir / modis_dir / modis_qc_dir
    to point at the newly downloaded files.
    """

    logger.info("\n[Stage -1]  GEE Data Download ...")





    has_point = (config.download_point is not None

                 and config.download_buffer_km is not None)

    has_roi   = (config.download_roi is not None)



    if not has_point and not has_roi:

        raise ValueError(

            "Download mode requires either:\n"

            "  download_point = (lon, lat)  +  download_buffer_km = <km>\n"

            "OR  download_roi = (xmin, ymin, xmax, ymax)\n"

            "Add these to the site definition in run.py."

        )

    if not config.download_start or not config.download_end:

        raise ValueError(

            "download_start and download_end (YYYY-MM-DD strings) are required."

        )





    try:

        import ee

        from data_downloader import download_site

    except ImportError as exc:

        raise ImportError(

            f"{exc}\n"

            "Install GEE: pip install earthengine-api requests tqdm"

        ) from exc



    try:

        ee.Initialize(project=config.gee_project)

    except Exception as exc:

        raise RuntimeError(

            f"GEE initialisation failed (project={config.gee_project!r}): {exc}\n"

            "Run: earthengine authenticate"

        ) from exc





    if has_point:

        lon, lat = config.download_point

        buffer_m = config.download_buffer_km * 1000.0

        roi = ee.Geometry.Point([lon, lat]).buffer(buffer_m).bounds()

        logger.info(f"  ROI: point ({lon}, {lat}) + {config.download_buffer_km} km")

    else:

        xmin, ymin, xmax, ymax = config.download_roi

        roi = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax])

        logger.info(f"  ROI: bbox [{xmin}, {ymin}, {xmax}, {ymax}]")





    site_id  = (config.site_id

                or os.path.basename(os.path.dirname(

                    config.output_dir.rstrip("/\\"))))

    out_root = os.path.dirname(os.path.dirname(

        config.output_dir.rstrip("/\\"))) or "data"



    logger.info(f"  Site ID  : {site_id}")

    logger.info(f"  Out root : {out_root}/")





    download_site(

        site_id       = site_id,

        roi           = roi,

        start_date    = config.download_start,

        end_date      = config.download_end,

        out_root      = out_root,

        include_bands = True,

        include_mask  = True,

        overwrite     = False,

        max_cloud_pct = config.download_max_cloud,

    )





    ld_lst  = os.path.join(out_root, site_id, "landsat", "LST")

    md_lst  = os.path.join(out_root, site_id, "modis",   "LST")

    md_mask = os.path.join(out_root, site_id, "modis",   "mask")



    if os.path.isdir(ld_lst):

        config.landsat_dir    = ld_lst + os.sep

        logger.info(f"  landsat_dir  → {config.landsat_dir!r}")

    if os.path.isdir(md_lst):

        config.modis_dir      = md_lst + os.sep

        config.modis_scale_factor = 0.02

        logger.info(f"  modis_dir    → {config.modis_dir!r}")

    if os.path.isdir(md_mask):

        config.modis_qc_dir   = md_mask + os.sep

        config.modis_qc_pattern = "MOD11A1.061_QC_Day_doy{date}000000_aid0001.tif"

        logger.info(f"  modis_qc_dir → {config.modis_qc_dir!r}")



    logger.info("  Download stage complete.")













def run_site(

    site_def:        dict,

    mode:            Optional[str] = None,

    run_download:    bool  = False,

    skip_dataprep:   bool  = False,

    skip_preprocess: bool  = False,

    skip_fusion:     bool  = False,

    skip_loo:        bool  = False,

    only_dataprep:   bool  = False,

    only_preprocess: bool  = False,

    zscore_thresh:   float = 2.5,

    use_effolki:     bool  = True,

    n_workers:       int   = 0,

) -> str:

    """
    Run the full pipeline for one site.

    mode (optional) controls which stages run:
        full        Download + all processing stages  (end-to-end)
        download    GEE data download only
        process     Full processing on existing data  (no download)
        preprocess  Data preparation + cleaning only  (Stages 0-1)
        fuse        Harmonization + fusion only       (Stages 2-3)
        validate    LOO validation only               (Stage 4)
        resume      Auto-detect and skip completed stages

    If mode is given it overrides the individual skip_*/only_* flags.
    Returns "OK", "FAILED", or "INTERRUPTED".
    """

    config = _build_config(site_def)

    logger = _setup_logging(config.output_dir)



    logger.info("" + "" * 63 + "")

    logger.info(f"  Pipeline — site: {site_def['name']}  mode: {mode or 'custom'}")

    logger.info("" + "" * 63 + "")

    logger.info(str(config))





    only_download = False

    if mode is not None:

        flags           = _mode_flags(mode, config)

        run_download    = flags["run_download"]

        skip_dataprep   = flags["skip_dataprep"]

        skip_preprocess = flags["skip_preprocess"]

        skip_fusion     = flags["skip_fusion"]

        skip_loo        = flags["skip_loo"]

        only_download   = flags.get("only_download",   False)

        only_dataprep   = flags.get("only_dataprep",   False)

        only_preprocess = flags.get("only_preprocess", False)

        logger.info(

            f"  Mode '{mode}': "

            f"download={run_download}  dataprep={not skip_dataprep}  "

            f"preprocess={not skip_preprocess}  fuse={not skip_fusion}  "

            f"validate={not skip_loo}"

        )





    if run_download:

        _run_download(config, logger)



    if only_download:

        logger.info("\n  Download-only mode — stopping after Stage -1.")

        return "OK"





    if not skip_dataprep:

        logger.info("\n[Stage 0]  Data preparation (scale → resample → co-register) ...")

        aligned_modis_files = prepare_data(

            config,

            do_scale    = (config.modis_scale_factor != 1.0),

            do_resample = True,

            do_coreg    = True,

            use_effolki = use_effolki,

            n_workers   = n_workers,

        )

        logger.info(f"  Aligned MODIS files ready: {len(aligned_modis_files)}")





        import os as _os

        aligned_dir = _os.path.join(config.output_dir, "data_prep", "3_aligned")

        if _os.path.isdir(aligned_dir):

            config.modis_dir        = aligned_dir

            config.modis_scale_factor = 1.0

    else:

        logger.info("\n[Stage 0]  Skipped (--skip-dataprep).")



    if only_dataprep:

        logger.info("\n  --only-dataprep set — stopping after Stage 0.")

        return "OK"





    if skip_preprocess:

        logger.info("\n[Stage 1]  Loading previously cleaned arrays ...")

        arrays = _load_cleaned(config, logger)

    else:

        logger.info("\n[Stage 1]  Preprocessing (cloud mask + Z-score filter) ...")

        arrays = preprocess_for_fusion(

            config,

            save_outputs  = True,

            zscore_thresh = zscore_thresh,

        )



    if only_preprocess:

        logger.info("\n  --only-preprocess set — stopping after Stage 1.")

        return "OK"





    if not skip_fusion:

        _run_harmonize_fuse(config, arrays, logger)

    else:

        logger.info("\n[Stage 2+3]  Skipped (--skip-fusion).")



        if not skip_loo:

            logger.info("  Running harmonization for LOO (no GeoTIFFs written) ...")

            _run_harmonize_fuse.__wrapped__ = True

            _run_harmonize_only(config, arrays, logger)





    if not skip_loo:

        _run_loo(config, arrays, logger)

    else:

        logger.info("\n[Stage 4]  Skipped (--skip-loo).")



    logger.info("\n  Pipeline complete.")

    return "OK"





def _run_harmonize_only(

    config:  Config,

    arrays:  dict,

    logger:  logging.Logger,

) -> None:

    """Harmonize MODIS without running fusion (needed for LOO when fusion is skipped)."""

    dataLD = arrays["dataLD"]

    clrLD  = arrays["clrLD"]

    Ldates = arrays["Ldates"]

    dataMD = arrays["dataMD"]

    clrMD  = arrays["clrMD"]

    Ddates = arrays["Ddates"]



    common_dates = sorted(set(Ldates.tolist()) & set(Ddates.tolist()))



    dataMD_harm = _lst_harmonize(

        dataLD  = dataLD,

        clrLD   = clrLD,

        Ldates  = Ldates,

        dataMD  = dataMD,

        clrMD   = clrMD,

        Ddates  = Ddates,

        logger  = logger,

    )

    arrays["dataMD_harm"]  = dataMD_harm

    arrays["clrMD_harm"]   = clrMD.copy()

    arrays["common_dates"] = common_dates













def run_all(

    sites_filter:    List[str],

    mode:            Optional[str] = None,

    run_download:    bool  = False,

    skip_dataprep:   bool  = False,

    skip_preprocess: bool  = False,

    skip_fusion:     bool  = False,

    skip_loo:        bool  = False,

    only_dataprep:   bool  = False,

    only_preprocess: bool  = False,

    zscore_thresh:   float = 2.5,

    use_effolki:     bool  = True,

    n_workers:       int   = 0,

) -> None:

    results = {}



    for site_def in SITES:

        name = site_def["name"]

        if sites_filter and name not in sites_filter:

            print(f"[skip]  {name}")

            continue



        print(f"\n{''*65}")

        print(f"  Site: {name}")

        print(f"{''*65}")



        try:

            status = run_site(

                site_def,

                mode            = mode,

                run_download    = run_download,

                skip_dataprep   = skip_dataprep,

                skip_preprocess = skip_preprocess,

                skip_fusion     = skip_fusion,

                skip_loo        = skip_loo,

                only_dataprep   = only_dataprep,

                only_preprocess = only_preprocess,

                zscore_thresh   = zscore_thresh,

                use_effolki     = use_effolki,

                n_workers       = n_workers,

            )

            results[name] = status



        except KeyboardInterrupt:

            results[name] = "INTERRUPTED"

            break

        except Exception:

            results[name] = "FAILED"

            traceback.print_exc()





    print(f"\n{''*65}")

    print("  Pipeline Summary")

    print(f"{''*65}")

    for name, status in results.items():

        mark = "v" if status == "OK" else "x"

        print(f"  {mark}  {name:<20}  {status}")



    failed = [n for n, s in results.items() if s == "FAILED"]

    if failed:

        print(f"\n  Failed sites: {', '.join(failed)}")

    elif results and all(s == "OK" for s in results.values()):

        print("\n  All sites completed successfully.")





def main() -> None:

    mode_help = "  |  ".join(f"{k}: {v}" for k, v in MODES.items())

    parser = argparse.ArgumentParser(

        description="LST Downscaling v1 — full pipeline runner.",

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    parser.add_argument(

        "--sites", nargs="*", default=None, metavar="NAME",

        help="Site names to process. Omit for all sites.",

    )





    parser.add_argument(

        "--mode", choices=list(MODES.keys()), default=None, metavar="MODE",

        help=(

            "Pipeline mode — controls which stages run (overrides --skip-* / "

            f"--only-* flags when set).  Choices:  {mode_help}"

        ),

    )





    parser.add_argument(

        "--skip-dataprep", action="store_true",

        help="Skip Stage 0 (assume aligned MODIS already exists).",

    )

    parser.add_argument(

        "--skip-preprocess", action="store_true",

        help="Skip Stage 1 and load existing output/cleaned/*.npy instead.",

    )

    parser.add_argument(

        "--skip-fusion", action="store_true",

        help="Skip Stage 3 (no GeoTIFFs written). Harmonization still runs for LOO.",

    )

    parser.add_argument(

        "--skip-loo", action="store_true",

        help="Skip Stage 4 leave-one-out validation.",

    )

    parser.add_argument(

        "--only-dataprep", action="store_true",

        help="Run Stage 0 only (scale + resample + co-register), then stop.",

    )

    parser.add_argument(

        "--only-preprocess", action="store_true",

        help="Run Stages 0-1 only, then stop.",

    )





    parser.add_argument(

        "--no-effolki", action="store_true",

        help="Disable EFolki local refinement (PCC global shift only). "

             "EFolki is ON by default when gefolki is installed.",

    )

    parser.add_argument(

        "--workers", type=int, default=0, metavar="N",

        help="Number of parallel workers for data prep (0 = auto).",

    )

    parser.add_argument(

        "--zscore", type=float, default=2.5, metavar="THRESH",

        help="Temporal Z-score threshold for cross-scene outlier removal.",

    )

    args = parser.parse_args()



    run_all(

        sites_filter    = args.sites or [],

        mode            = args.mode,



        skip_dataprep   = args.skip_dataprep,

        skip_preprocess = args.skip_preprocess,

        skip_fusion     = args.skip_fusion,

        skip_loo        = args.skip_loo,

        only_dataprep   = args.only_dataprep,

        only_preprocess = args.only_preprocess,

        zscore_thresh   = args.zscore,

        use_effolki     = not args.no_effolki,

        n_workers       = args.workers,

    )





if __name__ == "__main__":

    main()

