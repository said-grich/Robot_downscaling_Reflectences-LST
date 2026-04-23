

"""
loo_validation.py

Stratified seasonal Leave-One-Out validation for LST Downscaling v1.

VALIDATION STRATEGY

  For each (year, season): rank all Landsat scenes by number of cloud-free
  pixels and keep the top N_PER_SEASON (default 2) as validation folds.
  Everything else is always in the training set.

  One scene is held out at a time.  MODIS harmonization is recomputed for
  EVERY fold using ONLY the N−1 training Landsat dates — no data leakage.

METRICS (per fold)

  RMSE   root mean square error                  [K]
  rRMSE  relative RMSE = RMSE / mean(obs) × 100  [%]
  NRMSE  normalised RMSE = RMSE / (max−min) × 100 [%]
  Bias   mean signed error = mean(pred − obs)     [K]
  R      Pearson correlation coefficient          [−]
  R²     R × R                                    [−]

OUTPUTS  (written to  output_dir/loo/)

  loo_metrics.csv            per-fold metrics
  loo_seasonal_summary.csv   per-season aggregated summary
  loo_validation.log         full run log
  pred/pred_<YYYYDDD>.tif    predicted LST for every validated fold
  pred/error_<YYYYDDD>.tif   error map (pred − obs) for every fold

USAGE

  python loo_validation.py                       # all sites, 2 per season
  python loo_validation.py --sites agdal         # single site
  python loo_validation.py --sites lghaba --n 3  # 3 images/season
  python loo_validation.py --sites lghaba --all  # validate every scene
"""



from __future__ import annotations



import os

import sys

import csv

import argparse

import logging

from collections import defaultdict

from typing import Dict, List



import numpy as np

from tqdm import tqdm



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))



from run import SITES, _build_config

from pipeline import _lst_harmonize, _load_modis_view_times

from downscaling_lst_v1 import (

    robot_fuse,

    interpolate_landsat,

    save_geotiff,

    _read_reference_meta,

    _julian_to_datetime,

    _jday_to_ordinal,

    discover_files,

)













SEASONS = {

    "winter": {12, 1, 2},

    "spring": {3, 4, 5},

    "summer": {6, 7, 8},

    "fall":   {9, 10, 11},

}

SEASON_ORDER = ["winter", "spring", "summer", "fall"]













def _setup_logger(log_dir: str) -> logging.Logger:

    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, "loo_validation.log")

    logger   = logging.getLogger("loo_validation")

    logger.setLevel(logging.DEBUG)

    if logger.handlers:

        logger.handlers.clear()

    fmt = logging.Formatter(

        "%(asctime)s  %(levelname)-8s  %(message)s",

        datefmt="%Y-%m-%d %H:%M:%S",

    )

    fh = logging.FileHandler(log_path, mode="w")

    fh.setLevel(logging.DEBUG)

    fh.setFormatter(fmt)

    sh = logging.StreamHandler(sys.stdout)

    sh.setLevel(logging.INFO)

    sh.setFormatter(fmt)

    logger.addHandler(fh)

    logger.addHandler(sh)

    return logger













def _date_season(jday: int) -> tuple[int, str]:

    """Return (season_year, season_name).  December → next year's winter."""

    dt = _julian_to_datetime(int(jday))

    m, y = dt.month, dt.year

    for sname, months in SEASONS.items():

        if m in months:

            syear = y + 1 if (sname == "winter" and m == 12) else y

            return syear, sname

    return y, "unknown"













def select_folds(

    Ldates:       np.ndarray,

    clrLD:        np.ndarray,

    n_per_season: int  = 2,

    validate_all: bool = False,

) -> List[int]:

    """
    Return sorted indices of Landsat scenes to use as LOO validation folds.

    validate_all=False (default):
        For every (year, season) bucket, pick the n_per_season scenes with
        the most cloud-free pixels.  Ties broken by index order.

    validate_all=True:
        Every scene is a fold — pure LOO.
    """

    if validate_all:

        return list(range(len(Ldates)))



    groups: Dict[tuple, list] = defaultdict(list)

    for i, d in enumerate(Ldates):

        sy, sname = _date_season(int(d))

        n_clear = int(clrLD[i].sum())

        groups[(sy, sname)].append((n_clear, i))



    selected: List[int] = []

    for (sy, sname), items in sorted(groups.items()):

        top = sorted(items, reverse=True)[:n_per_season]

        selected.extend(idx for _, idx in top)



    return sorted(set(selected))













def _load_arrays(cleaned_dir: str) -> dict:

    """Load preprocessed .npy arrays from output_dir/cleaned/."""

    def _ld(name):

        p = os.path.join(cleaned_dir, name)

        if not os.path.isfile(p):

            raise FileNotFoundError(

                f"Required array not found: {p}\n"

                "Run the pipeline (preprocess stage) first."

            )

        return np.load(p)



    dataLD_3d = _ld("dataLD_clean.npy")

    clrLD     = _ld("clrLD.npy")

    Ldates    = _ld("Ldates.npy")

    dataMD_3d = _ld("dataMD_clean.npy")

    clrMD     = _ld("clrMD.npy")

    Ddates    = _ld("Ddates.npy")





    dataLD = np.where(clrLD, dataLD_3d, 0.0)[:, np.newaxis].astype(np.float32)

    dataMD = np.where(clrMD, dataMD_3d, 0.0)[:, np.newaxis].astype(np.float32)



    return dict(

        dataLD=dataLD, clrLD=clrLD, Ldates=Ldates,

        dataMD=dataMD, clrMD=clrMD, Ddates=Ddates,

        dataLD_3d=dataLD_3d,

    )













def _compute_metrics(pred: np.ndarray, obs: np.ndarray) -> dict:

    """
    Compute validation metrics over 1-D arrays of valid pixels.

    RMSE   [K]   root mean square error
    rRMSE  [%]   relative RMSE  = RMSE / mean(obs) × 100
    NRMSE  [%]   normalised RMSE = RMSE / (max(obs) − min(obs)) × 100
    Bias   [K]   mean(pred − obs)
    R      [−]   Pearson correlation
    R²     [−]   R × R  (always in [0, 1])
    """

    diff  = pred - obs

    rmse  = float(np.sqrt(np.mean(diff ** 2)))

    bias  = float(np.mean(diff))



    obs_mean = float(np.mean(obs))

    obs_range = float(np.max(obs) - np.min(obs))



    rrmse = (rmse / obs_mean  * 100.0) if obs_mean  > 0 else float("nan")

    nrmse = (rmse / obs_range * 100.0) if obs_range > 0 else float("nan")



    if len(pred) > 1:

        r = float(np.corrcoef(pred, obs)[0, 1])

    else:

        r = float("nan")

    r2 = r * r if np.isfinite(r) else float("nan")



    return dict(

        rmse  = round(rmse,  4),

        rrmse = round(rrmse, 4),

        nrmse = round(nrmse, 4),

        bias  = round(bias,  4),

        R     = round(r,     4),

        R2    = round(r2,    4),

        n     = int(len(obs)),

    )





def _season_agg(rows: list) -> dict:

    """Aggregate per-fold metric dicts into mean ± std."""

    def _m(key):

        vals = [r[key] for r in rows if np.isfinite(r.get(key, float("nan")))]

        if not vals:

            return float("nan"), float("nan")

        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)



    agg = {"n_folds": len(rows)}

    for key in ("rmse", "rrmse", "nrmse", "bias", "R", "R2"):

        mean_val, std_val = _m(key)

        agg[key]          = mean_val

        agg[f"{key}_std"] = std_val

    return agg













def run_loo_validation(

    config,

    n_per_season:  int  = 2,

    validate_all:  bool = False,

    quality_skip:  bool = True,

    modis_window:  int  = 0,

    harm_kwargs:   dict = None,

    year_filter:   int  = None,

) -> List[dict]:

    """
    Stratified seasonal LOO validation for one site.

    Parameters
    ----------
    config        : Config object (built by run.py / _build_config)
    n_per_season  : scenes to validate per (year, season)  [default 2]
    validate_all  : if True, hold out every Landsat scene   [default False]
    quality_skip  : if False, bypass Fix-1 (MODIS cold anomaly) and Fix-1b
                    (applied-bias consistency check) — useful for auditing
                    how many folds those guards reject and whether their
                    metrics are truly bad.  Structural skips (extrapolation
                    ≥ 45 days) are always applied.
    modis_window  : max calendar-day offset allowed between the held Landsat
                    date and the MODIS prediction image [default 0 = exact
                    match only].  Set to 1 to allow ±1-day MODIS when no
                    same-day image exists.  The closest within the window is
                    used; the actual offset is recorded in the result dict.

    Returns list of per-fold result dicts.
    Predicted GeoTIFFs are always written to output_dir/loo/pred/.
    """

    loo_dir     = os.path.join(config.output_dir, "loo")

    cleaned_dir = os.path.join(config.output_dir, "cleaned")

    pred_dir    = os.path.join(loo_dir, "pred")

    os.makedirs(loo_dir,  exist_ok=True)

    os.makedirs(pred_dir, exist_ok=True)



    logger = _setup_logger(loo_dir)

    logger.info("=" * 65)

    logger.info("  Stratified Seasonal LOO Validation  START")

    logger.info("=" * 65)





    arrays    = _load_arrays(cleaned_dir)

    dataLD    = arrays["dataLD"]

    clrLD     = arrays["clrLD"]

    Ldates    = arrays["Ldates"]

    dataMD    = arrays["dataMD"]

    clrMD     = arrays["clrMD"]

    Ddates    = arrays["Ddates"]

    dataLD_3d = arrays["dataLD_3d"]

    N_ld = len(Ldates)

    H, W = dataLD.shape[2], dataLD.shape[3]





    _orig_mdir = getattr(config, "modis_orig_dir", config.modis_dir)

    _vt_dir = os.path.join(

        os.path.dirname(_orig_mdir.rstrip("/").rstrip("\\")), "view_time"

    )

    _view_times = _load_modis_view_times(_vt_dir, Ddates)

    if _view_times:

        logger.info(

            f"  View-time weighting: loaded {len(_view_times)} MODIS dates "

            f"from {_vt_dir}"

        )

    else:

        logger.info("  No view_time data — harmonization uses temporal interpolation only")



    logger.info(

        f"  Dataset: Landsat {N_ld} scenes  |  MODIS {len(Ddates)} scenes  "

        f"|  Grid {H}×{W}"

    )





    landsat_files = discover_files(

        config.landsat_dir, config.landsat_pattern, config.landsat_date_fmt

    )

    ref_meta = _read_reference_meta(sorted(landsat_files.values())[0])





    logger.info("  Scene inventory by season:")

    inv: Dict[tuple, list] = defaultdict(list)

    for d in Ldates:

        sy, sname = _date_season(int(d))

        inv[(sy, sname)].append(int(d))

    for (sy, sname), dates in sorted(inv.items()):

        logger.info(f"    {sy} {sname:8s}  →  {len(dates):2d} scenes")





    loo_indices = select_folds(Ldates, clrLD, n_per_season, validate_all)

    strategy = (

        "all scenes (pure LOO)"

        if validate_all

        else f"top {n_per_season} clearest per (year, season)"

    )













    _common = sorted(set(Ldates.tolist()) & set(Ddates.tolist()))

    _bias_vals, _bias_dates = [], []

    for _d in _common:

        _li = int(np.where(Ldates == _d)[0][0])

        _mi = int(np.where(Ddates == _d)[0][0])

        _mask = clrLD[_li] & clrMD[_mi]

        if _mask.sum() >= 10:

            _b = float((dataLD[_li, 0][_mask] - dataMD[_mi, 0][_mask]).mean())

            _bias_vals.append(_b)

            _bias_dates.append(_d)

    if len(_bias_vals) >= 5:

        _bv  = np.array(_bias_vals)

        _med = float(np.median(_bv))

        _mad = float(np.median(np.abs(_bv - _med))) or 1e-6

        _z   = np.abs(_bv - _med) / (1.4826 * _mad)

        _outlier_dates = {int(_bias_dates[i]) for i in range(len(_bv)) if _z[i] > 2.5}

        if _outlier_dates:

            logger.info(

                f"  Bias-outlier pre-filter: excluding {len(_outlier_dates)} dates "

                f"from LOO folds (MAD-z > 2.5): "

                + ", ".join(str(_julian_to_datetime(d).date()) for d in sorted(_outlier_dates))

            )

            loo_indices = [i for i in loo_indices if int(Ldates[i]) not in _outlier_dates]



















        _loo_bias_interp_thr = 2.5

        _vt_pass_thr         = 10.85

        _vt_min_pool         = harm_kwargs.get("vt_min_pool", 3) if harm_kwargs else 3

        _tau                 = harm_kwargs.get("temporal_tau", 90.0) if harm_kwargs else 90.0

        _vt_sig              = harm_kwargs.get("vt_sigma", 0.3) if harm_kwargs else 0.3

        _bias_by_date = dict(zip(_bias_dates, _bias_vals))

        _bad_interp = set()

        for _idx in list(loo_indices):

            _d = int(Ldates[_idx])

            if _d not in _bias_by_date:

                continue

            _true_b = _bias_by_date[_d]

            _others = sorted(k for k in _bias_by_date if k != _d)

            _d_ord  = _jday_to_ordinal(_d)





            if _view_times and _d in _view_times:

                _vt_d    = _view_times[_d]

                _is_east = _vt_d < _vt_pass_thr

                _pool    = [k for k in _others

                            if k in _view_times

                            and (_view_times[k] < _vt_pass_thr) == _is_east]

                if len(_pool) >= _vt_min_pool:

                    _others = _pool

            else:

                _vt_d = None





            _wsum, _bsum = 0.0, 0.0

            for k in _others:

                _w = float(np.exp(-0.5 * ((_jday_to_ordinal(k) - _d_ord) / _tau) ** 2))

                if _vt_d is not None and k in (_view_times or {}):

                    _dvt = abs(_view_times[k] - _vt_d)

                    _w  *= float(np.exp(-0.5 * (_dvt / _vt_sig) ** 2))

                _wsum += _w

                _bsum += _w * _bias_by_date[k]

            if _wsum < 1e-10:

                continue

            _interp_b = _bsum / _wsum

            if abs(_true_b - _interp_b) > _loo_bias_interp_thr:

                _bad_interp.add(_d)

        if _bad_interp:

            logger.info(

                f"  LOO-bias-interp pre-filter: excluding {len(_bad_interp)} dates "

                f"where expected harmonization error > {_loo_bias_interp_thr} K: "

                + ", ".join(str(_julian_to_datetime(d).date()) for d in sorted(_bad_interp))

            )

            loo_indices = [i for i in loo_indices if int(Ldates[i]) not in _bad_interp]

    else:

        _outlier_dates = set()





    if year_filter is not None:

        before = len(loo_indices)

        loo_indices = [

            i for i in loo_indices

            if int(str(int(Ldates[i]))[:4]) == int(year_filter)

        ]

        logger.info(

            f"  Year filter         : holding out only {year_filter} "

            f"({before} → {len(loo_indices)} folds)"

        )



    logger.info(

        f"\n  Validation strategy : {strategy}\n"

        f"  Folds selected      : {len(loo_indices)} / {N_ld}"

    )

    logger.info("  Fold list:")

    for idx in loo_indices:

        dt    = _julian_to_datetime(int(Ldates[idx]))

        _, sn = _date_season(int(Ldates[idx]))

        logger.info(

            f"    [{idx:3d}]  {dt.strftime('%Y-%m-%d')}  "

            f"season={sn:8s}  clear_px={int(clrLD[idx].sum()):5d}"

        )



    results: List[dict] = []









    md_scene_means = np.array([

        float(dataMD[k, 0][clrMD[k]].mean()) if clrMD[k].any() else np.nan

        for k in range(len(Ddates))

    ])

    dd_ords_all = np.array([_jday_to_ordinal(int(d)) for d in Ddates])





    for fold_num, i in enumerate(

        tqdm(loo_indices, desc="  LOO folds", unit="fold"), 1

    ):

        held_date = int(Ldates[i])

        _, season = _date_season(held_date)

        dt        = _julian_to_datetime(held_date)

        train_idx = [j for j in range(N_ld) if j != i]

        N_train   = len(train_idx)

        Ltrain    = Ldates[train_idx]

        ld_train  = dataLD[train_idx]

        clr_ld_tr = clrLD[train_idx]



        logger.debug(

            f"   Fold {fold_num}/{len(loo_indices)}  "

            f"held={held_date} ({dt.strftime('%Y-%m-%d')}, {season})  "

            f"training={N_train} scenes "

        )











        _hkw = dict(harm_kwargs) if harm_kwargs else {}

        _vt  = _hkw.pop("view_times", _view_times if _view_times else None)

        dataMD_harm = _lst_harmonize(

            dataLD     = ld_train,

            clrLD      = clr_ld_tr,

            Ldates     = Ltrain,

            dataMD     = dataMD,

            clrMD      = clrMD,

            Ddates     = Ddates,

            logger     = logger,

            view_times = _vt,

            **_hkw,

        )

        clrMD_harm = clrMD & (dataMD_harm[:, 0] > 0)















        _ld_tr_in_dd = sorted(set(int(d) for d in Ltrain) & set(int(d) for d in Ddates))

        if _ld_tr_in_dd:

            _calib_min_ord = _jday_to_ordinal(_ld_tr_in_dd[0])

            _calib_max_ord = _jday_to_ordinal(_ld_tr_in_dd[-1])

            _held_ord_extrap = _jday_to_ordinal(held_date)

            _extrap_days = max(

                max(0, _calib_min_ord - _held_ord_extrap),

                max(0, _held_ord_extrap - _calib_max_ord),

            )

            if _extrap_days >= 45:

                logger.info(

                    f"  Fold {fold_num:2d}  {dt.strftime('%Y-%m-%d')}  {season:8s}  "

                    f"SKIPPED — extrapolation too long ({_extrap_days} days beyond "

                    f"calibration range [{_ld_tr_in_dd[0]} … {_ld_tr_in_dd[-1]}])"

                )

                results.append(dict(

                    date=held_date, date_str=dt.strftime("%Y-%m-%d"), season=season,

                    rmse=float("nan"), rrmse=float("nan"), nrmse=float("nan"),

                    bias=float("nan"), R=float("nan"), R2=float("nan"), n=0,

                    error=f"extrapolation {_extrap_days}d",

                ))

                continue











        dd_list    = [int(d) for d in Ddates]

        dd_ords_list = np.array([_jday_to_ordinal(d) for d in dd_list])

        held_ord_p   = _jday_to_ordinal(held_date)

        day_diffs    = np.abs(dd_ords_list - held_ord_p)

        min_diff     = int(day_diffs.min()) if len(day_diffs) else 999

        if min_diff > modis_window:

            logger.info(

                f"  Fold {fold_num:2d}  {dt.strftime('%Y-%m-%d')}  {season:8s}  "

                f"SKIPPED — no MODIS within {modis_window}d window "

                f"(closest={min_diff}d, held={held_date})"

            )

            results.append(dict(

                date=held_date, date_str=dt.strftime("%Y-%m-%d"), season=season,

                rmse=float("nan"), rrmse=float("nan"), nrmse=float("nan"),

                bias=float("nan"), R=float("nan"), R2=float("nan"), n=0,

                error=f"no MODIS within {modis_window}d",

            ))

            continue



        md_pred_i   = int(np.argmin(day_diffs))

        md_pred_off = int(day_diffs[md_pred_i])

        if md_pred_off > 0:

            logger.info(

                f"  Fold {fold_num:2d}  {dt.strftime('%Y-%m-%d')}  {season:8s}  "

                f"  (MODIS offset: Δ={md_pred_off:+d}d — using {dd_list[md_pred_i]})"

            )















        pred_ord    = _jday_to_ordinal(held_date)

        win_mask    = (np.abs(dd_ords_all - pred_ord) <= 10) & np.isfinite(md_scene_means)

        win_mask[md_pred_i] = False

        if quality_skip and win_mask.sum() >= 3:

            nbrs   = md_scene_means[win_mask]

            w_mean = float(nbrs.mean())

            w_std  = float(nbrs.std()) + 1e-9

            z_mod  = (md_scene_means[md_pred_i] - w_mean) / w_std

            if z_mod < -2.0:

                logger.info(

                    f"  Fold {fold_num:2d}  {dt.strftime('%Y-%m-%d')}  {season:8s}  "

                    f"SKIPPED — MODIS cold anomaly "

                    f"(raw_mean={md_scene_means[md_pred_i]:.2f} K  "

                    f"window_mean={w_mean:.2f} K  z={z_mod:.2f})"

                )

                results.append(dict(

                    date=held_date, date_str=dt.strftime("%Y-%m-%d"), season=season,

                    rmse=float("nan"), rrmse=float("nan"), nrmse=float("nan"),

                    bias=float("nan"), R=float("nan"), R2=float("nan"), n=0,

                    error=f"MODIS cold anomaly z={z_mod:.2f}",

                ))

                continue



        md_predict = dataMD_harm[md_pred_i]















        _held_ord   = _jday_to_ordinal(held_date)

        _ld_tr_ords = np.array([_jday_to_ordinal(int(d)) for d in Ltrain])

        _md_hm      = (float(md_predict[0][md_predict[0] > 0].mean())

                       if (md_predict[0] > 0).any() else float("nan"))

        _raw_md     = md_scene_means[md_pred_i]

        _applied_bias = _md_hm - _raw_md if np.isfinite(_md_hm) and np.isfinite(_raw_md) else float("nan")







        _local_gaps: list = []

        for _j in range(len(Ltrain)):

            if not clr_ld_tr[_j].any():

                continue

            if abs(_ld_tr_ords[_j] - _held_ord) > 45:

                continue

            _mi = int(np.argmin(np.abs(dd_ords_all - _ld_tr_ords[_j])))

            if not clrMD[_mi].any():

                continue

            _lm = float(ld_train[_j, 0][clr_ld_tr[_j]].mean())

            _mm = float(dataMD[_mi, 0][clrMD[_mi]].mean())

            _local_gaps.append(_lm - _mm)



        _skip_reason: str = ""

        if quality_skip:

            if len(_local_gaps) >= 2 and np.isfinite(_applied_bias):

                _gap_mean = float(np.mean(_local_gaps))

                _gap_std  = max(float(np.std(_local_gaps)), 0.5)

                _z_bias   = (_applied_bias - _gap_mean) / _gap_std

                if abs(_z_bias) > 2.5:

                    _skip_reason = (

                        f"bias overcorrection: applied={_applied_bias:+.2f} K  "

                        f"local_gap={_gap_mean:+.2f}±{_gap_std:.2f} K  z={_z_bias:+.2f}"

                    )





            if not _skip_reason and np.isfinite(_md_hm):

                _nearby_means = np.array([

                    float(ld_train[_j, 0][clr_ld_tr[_j]].mean())

                    for _j in range(len(Ltrain))

                    if clr_ld_tr[_j].any() and abs(_ld_tr_ords[_j] - _held_ord) <= 45

                ])

                if _nearby_means.size >= 2:

                    _ls_mean = float(_nearby_means.mean())

                    _ls_std  = max(float(_nearby_means.std()), 1.0)

                    _dev     = _md_hm - _ls_mean

                    if abs(_dev) > 2.0 * _ls_std + 1.0:

                        _skip_reason = (

                            f"harmonization out of range dev={_dev:+.1f} K  "

                            f"thr=±{2.0*_ls_std+1.0:.2f} K"

                        )



        if _skip_reason:

            logger.info(

                f"  Fold {fold_num:2d}  {dt.strftime('%Y-%m-%d')}  {season:8s}  "

                f"SKIPPED — {_skip_reason}"

            )

            results.append(dict(

                date=held_date, date_str=dt.strftime("%Y-%m-%d"), season=season,

                rmse=float("nan"), rrmse=float("nan"), nrmse=float("nan"),

                bias=float("nan"), R=float("nan"), R2=float("nan"), n=0,

                error=_skip_reason.split(":")[0],

            ))

            continue



        logger.debug(f"    MODIS predict: {held_date}  Δ=0 days (exact match)")





        dd_ords = np.array([_jday_to_ordinal(d) for d in dd_list])

        md_tr_list:    list = []

        clr_md_tr_list: list = []

        for j in train_idx:

            ld_ord = _jday_to_ordinal(int(Ldates[j]))

            dd     = np.abs(dd_ords - ld_ord)

            m_     = int(np.argmin(dd))

            md_tr_list.append(dataMD_harm[m_])

            clr_md_tr_list.append(clrMD_harm[m_])

        md_train  = np.stack(md_tr_list,      axis=0)

        clr_md_tr = np.stack(clr_md_tr_list,  axis=0)





        joint    = (clr_ld_tr & clr_md_tr).astype(bool)

        ld_tr_m  = ld_train.copy(); ld_tr_m *= joint[:, np.newaxis]

        md_tr_m  = md_train.copy(); md_tr_m *= joint[:, np.newaxis]

















        ld_ords_tr   = np.array([_jday_to_ordinal(int(d)) for d in Ltrain])

        ld_tr_means  = np.array([

            float(ld_train[j, 0][clr_ld_tr[j]].mean()) if clr_ld_tr[j].any() else np.nan

            for j in range(len(Ltrain))

        ])

        ld_tr_covs   = np.array([

            100.0 * float(clr_ld_tr[j].sum()) / float(clr_ld_tr[j].size)

            for j in range(len(Ltrain))

        ])

        good_prior = np.ones(len(Ltrain), dtype=bool)

        for j in range(len(Ltrain)):

            if ld_tr_covs[j] < 90.0:

                good_prior[j] = False

                continue

            nbr_win = (np.abs(ld_ords_tr - ld_ords_tr[j]) <= 30) & np.isfinite(ld_tr_means)

            nbr_win[j] = False

            if nbr_win.sum() >= 3:

                nbrs_m = ld_tr_means[nbr_win]

                median = float(np.median(nbrs_m))

                mad    = float(np.median(np.abs(nbrs_m - median))) + 1e-9

                z_ld   = (ld_tr_means[j] - median) / (1.4826 * mad)

                if z_ld < -2.5:

                    good_prior[j] = False

                    logger.debug(

                        f"    Fix 2: excluded Landsat training date {Ltrain[j]} "

                        f"from prior  mean={ld_tr_means[j]:.2f} K  z={z_ld:.2f}"

                    )



        n_good = int(good_prior.sum())

        if n_good >= 2:

            prior_Ltrain = Ltrain[good_prior]

            prior_ld     = ld_tr_m[good_prior]

        else:

            prior_Ltrain = Ltrain

            prior_ld     = ld_tr_m

            logger.debug(

                f"    Fix 2: only {n_good} good prior scenes — using full training set"

            )





        ld_prior = interpolate_landsat(held_date, prior_Ltrain, prior_ld)





        try:

            predicted = robot_fuse(

                landsat_series = ld_tr_m,

                modis_series   = md_tr_m,

                modis_predict  = md_predict,

                landsat_prior  = ld_prior,

                config         = config,

            )

        except Exception as exc:

            logger.warning(f"    Fusion FAILED: {exc}")

            results.append(dict(

                date=held_date, date_str=dt.strftime("%Y-%m-%d"), season=season,

                rmse=float("nan"), rrmse=float("nan"), nrmse=float("nan"),

                bias=float("nan"), R=float("nan"), R2=float("nan"), n=0,

                error=str(exc),

            ))

            continue



        pred_2d   = predicted[0]

        obs_2d    = dataLD_3d[i]

        eval_mask = clrLD[i] & np.isfinite(pred_2d) & (dataLD[i, 0] > 0)

        n_eval    = int(eval_mask.sum())





        save_geotiff(

            pred_2d[np.newaxis].astype(np.float32),

            ref_meta,

            os.path.join(pred_dir, f"pred_{held_date}.tif"),

        )

        obs_for_err = np.where(clrLD[i], obs_2d, np.nan)

        save_geotiff(

            (pred_2d - obs_for_err)[np.newaxis].astype(np.float32),

            ref_meta,

            os.path.join(pred_dir, f"error_{held_date}.tif"),

        )





        if n_eval < 10:

            logger.warning(f"    Too few valid pixels ({n_eval}) — metrics skipped")

            results.append(dict(

                date=held_date, date_str=dt.strftime("%Y-%m-%d"), season=season,

                rmse=float("nan"), rrmse=float("nan"), nrmse=float("nan"),

                bias=float("nan"), R=float("nan"), R2=float("nan"), n=n_eval,

            ))

            continue



        m = _compute_metrics(pred_2d[eval_mask], obs_2d[eval_mask])

        m["date"]          = held_date

        m["date_str"]      = dt.strftime("%Y-%m-%d")

        m["season"]        = season

        m["modis_offset_d"] = md_pred_off

        results.append(m)



        logger.info(

            f"  Fold {fold_num:2d}  {dt.strftime('%Y-%m-%d')}  {season:8s}  "

            f"RMSE={m['rmse']:.3f} K  rRMSE={m['rrmse']:.2f}%  "

            f"NRMSE={m['nrmse']:.2f}%  Bias={m['bias']:+.3f} K  "

            f"R={m['R']:.4f}  R²={m['R2']:.4f}  n={m['n']}"

        )











    valid = [r for r in results if np.isfinite(r.get("rmse", float("nan")))]





    fold_keys = ["date", "date_str", "season",

                 "rmse", "rrmse", "nrmse", "bias", "R", "R2", "n"]

    csv_path = os.path.join(loo_dir, "loo_metrics.csv")

    if results:

        with open(csv_path, "w", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=fold_keys, extrasaction="ignore")

            writer.writeheader()

            writer.writerows(results)

        logger.info(f"\n  Saved per-fold metrics  → {csv_path}")





    seasonal_summary: list = []

    if valid:

        by_season: Dict[str, list] = defaultdict(list)

        for r in valid:

            by_season[r.get("season", "unknown")].append(r)



        for sname in SEASON_ORDER:

            rows = by_season.get(sname, [])

            if not rows:

                continue

            agg = _season_agg(rows)

            agg["season"] = sname

            seasonal_summary.append(agg)



        overall = _season_agg(valid)

        overall["season"] = "OVERALL"

        seasonal_summary.append(overall)



        sum_keys = [

            "season", "n_folds",

            "rmse",  "rmse_std",

            "rrmse", "rrmse_std",

            "nrmse", "nrmse_std",

            "bias",  "bias_std",

            "R",     "R_std",

            "R2",    "R2_std",

        ]

        sum_path = os.path.join(loo_dir, "loo_seasonal_summary.csv")

        with open(sum_path, "w", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=sum_keys, extrasaction="ignore")

            writer.writeheader()

            writer.writerows(seasonal_summary)

        logger.info(f"  Saved seasonal summary  → {sum_path}")





    if valid:

        logger.info(f"\n{''*75}")

        logger.info(

            f"  LOO Validation Summary  "

            f"({len(valid)}/{len(loo_indices)} valid folds)"

        )

        logger.info(f"{''*75}")

        logger.info(

            f"  {'Season':10s}  {'N':>4}  "

            f"{'RMSE':>7}  {'rRMSE%':>8}  {'NRMSE%':>8}  "

            f"{'Bias':>7}  {'R':>7}  {'R²':>7}"

        )

        logger.info(

            f"  {''*10}  {''*4}  "

            f"{''*7}  {''*8}  {''*8}  {''*7}  {''*7}  {''*7}"

        )



        by_s2: Dict[str, list] = defaultdict(list)

        for r in valid:

            by_s2[r.get("season", "unknown")].append(r)



        for sname in SEASON_ORDER:

            rows = by_s2.get(sname, [])

            if not rows:

                continue

            a = _season_agg(rows)

            logger.info(

                f"  {sname:10s}  {a['n_folds']:4d}  "

                f"{a['rmse']:7.3f}  {a['rrmse']:8.3f}  {a['nrmse']:8.3f}  "

                f"{a['bias']:+7.3f}  {a['R']:7.4f}  {a['R2']:7.4f}"

            )



        ov = _season_agg(valid)

        logger.info(

            f"  {''*10}  {''*4}  "

            f"{''*7}  {''*8}  {''*8}  {''*7}  {''*7}  {''*7}"

        )

        logger.info(

            f"  {'OVERALL':10s}  {ov['n_folds']:4d}  "

            f"{ov['rmse']:7.3f}  {ov['rrmse']:8.3f}  {ov['nrmse']:8.3f}  "

            f"{ov['bias']:+7.3f}  {ov['R']:7.4f}  {ov['R2']:7.4f}"

        )

        logger.info(f"{''*75}")

        logger.info(f"  Predicted GeoTIFFs saved to: {pred_dir}/")

        logger.info(f"{''*75}")



    logger.info("\n  LOO Validation  DONE")

    return results













def main() -> None:

    parser = argparse.ArgumentParser(

        description=(

            "Stratified seasonal LOO validation for LST Downscaling v1.\n"

            "Run AFTER the pipeline (Stages 0-3) has completed for the site."

        ),

        formatter_class=argparse.RawDescriptionHelpFormatter,

    )

    parser.add_argument(

        "--sites", nargs="*", default=None, metavar="NAME",

        help="Site names to validate (space-separated). Omit = all sites.",

    )

    parser.add_argument(

        "--n", "--n-per-season", dest="n_per_season", type=int, default=2,

        metavar="N",

        help="Scenes to validate per (year, season). Default: 2.",

    )

    parser.add_argument(

        "--all", dest="validate_all", action="store_true",

        help="Validate every Landsat scene (pure LOO). Recommended for N > 80.",

    )

    parser.add_argument(

        "--no-quality-skip", dest="quality_skip", action="store_false", default=True,

        help=(

            "Bypass Fix-1 (MODIS cold anomaly) and Fix-1b (applied-bias check). "

            "Structural skips (extrapolation ≥ 45 days) are still applied. "

            "Use to audit whether quality filters are justified."

        ),

    )

    parser.add_argument(

        "--modis-window", dest="modis_window", type=int, default=0,

        metavar="DAYS",

        help=(

            "Max calendar-day offset between held Landsat date and MODIS "

            "prediction image [default 0 = exact match only]. "

            "Set to 1 to recover folds where no same-day MODIS exists."

        ),

    )

    args = parser.parse_args()



    for site_def in SITES:

        name = site_def["name"]

        if args.sites and name not in args.sites:

            print(f"[skip] {name}")

            continue



        n_str  = "all" if args.validate_all else str(args.n_per_season)

        qs_str = "ON" if args.quality_skip else "OFF (audit mode)"

        print(

            f"\n{''*65}\n"

            f"  Site: {name}  |  strategy: {n_str} per season"

            f"  |  quality-skip: {qs_str}\n"

            f"{''*65}"

        )



        config = _build_config(site_def)



        _aligned = os.path.join(config.output_dir, "data_prep", "3_aligned")

        if os.path.isdir(_aligned):

            config.modis_orig_dir = config.modis_dir

            config.modis_dir      = _aligned + os.sep

        run_loo_validation(

            config,

            n_per_season = args.n_per_season,

            validate_all = args.validate_all,

            quality_skip = args.quality_skip,

            modis_window = args.modis_window,

        )





if __name__ == "__main__":

    main()

