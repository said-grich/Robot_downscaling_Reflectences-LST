

"""
pipeline.py
-----------
Reflectance fusion v0 pipeline based on the original ROBOT workflow.
"""



from __future__ import annotations



import argparse

import glob

import os

import re

from dataclasses import dataclass



import numpy as np

import rasterio

from rasterio.warp import reproject, Resampling



from data_downloader import download_site

from data_preparation import (

    crop_modis_to_landsat,

    co_register_images,

    resample_modis_folder,

    scale_modis_to_01_parallel,

)

from harmonization import ROBOT_harmoniz

from robot_fusion import main_fusion_workflow





@dataclass

class Config:

    site_id: str

    landsat_bands_dir: str

    landsat_mask_dir: str

    modis_reflectance_dir: str

    modis_mask_dir: str

    fusion_dir: str

    download_point: tuple[float, float] | None = None

    download_buffer_km: float | None = None

    download_roi: tuple[float, float, float, float] | None = None

    download_start: str | None = None

    download_end: str | None = None

    download_max_cloud: float = 90.0

    period_days: int = 120





def _julian_from_name(path: str) -> int:

    name = os.path.basename(path)

    m = re.search(r"doy(\d{7})", name)

    if m:

        return int(m.group(1))

    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)

    if m:

        from datetime import datetime

        return int(datetime.strptime(m.group(1), "%Y-%m-%d").strftime("%Y%j"))

    raise ValueError(f"No date found in filename: {name}")





def _landsat_clear_mask(qa: np.ndarray) -> np.ndarray:

    return (

        ((qa >> 1) & 1) == 0

    ) & (

        ((qa >> 2) & 1) == 0

    ) & (

        ((qa >> 3) & 1) == 0

    ) & (

        ((qa >> 4) & 1) == 0

    )





def _modis_clear_mask(state: np.ndarray) -> np.ndarray:

    cloud_state = (state & 0b11) == 0

    cloud_shadow = ((state >> 2) & 1) == 0

    cirrus = ((state >> 8) & 0b11) <= 1

    return cloud_state & cloud_shadow & cirrus





def _rename_cropped(folder: str) -> None:

    for path in glob.glob(os.path.join(folder, "*_cropped.tif")):

        dst = path.replace("_cropped", "")

        os.replace(path, dst)





def _load_landsat_stack(config: Config):

    files = sorted(glob.glob(os.path.join(config.landsat_bands_dir, "*.tif")))

    data, masks, dates = [], [], []

    for path in files:

        date = _julian_from_name(path)

        qa_path = os.path.join(

            config.landsat_mask_dir,

            f"Landsat_QA_{os.path.basename(path).replace('Landsat_bands_', '').replace('.tif', '')}.tif",

        )

        with rasterio.open(path) as src:

            arr = src.read().astype(np.float32)

        if os.path.isfile(qa_path):

            with rasterio.open(qa_path) as qa_src:

                qa = qa_src.read(1)

            mask = _landsat_clear_mask(qa)

        else:

            mask = np.all(np.isfinite(arr), axis=0)

        arr[:, ~mask] = 0.0

        data.append(arr)

        masks.append(mask)

        dates.append(date)

    return np.stack(data), np.stack(masks), np.array(dates, dtype=np.int64)





def _load_modis_stack(modis_dir: str, mask_dir: str, reference_path: str):

    files = sorted(glob.glob(os.path.join(modis_dir, "*.tif")))

    data, masks, dates = [], [], []



    with rasterio.open(reference_path) as ref:

        ref_meta = ref.meta.copy()

        ref_transform = ref.transform

        ref_crs = ref.crs

        ref_h = ref.height

        ref_w = ref.width



    for path in files:

        date = _julian_from_name(path)

        mask_candidates = glob.glob(os.path.join(mask_dir, f"*doy{date}*.tif"))

        with rasterio.open(path) as src:

            arr = src.read().astype(np.float32)

        if mask_candidates:

            with rasterio.open(mask_candidates[0]) as mask_src:

                state = mask_src.read(1)

                dst = np.zeros((ref_h, ref_w), dtype=state.dtype)

                reproject(

                    source=state,

                    destination=dst,

                    src_transform=mask_src.transform,

                    src_crs=mask_src.crs,

                    dst_transform=ref_transform,

                    dst_crs=ref_crs,

                    resampling=Resampling.nearest,

                )

            mask = _modis_clear_mask(dst)

        else:

            mask = np.all(np.isfinite(arr), axis=0)

        arr[:, ~mask] = 0.0

        data.append(arr)

        masks.append(mask)

        dates.append(date)

    return np.stack(data), np.stack(masks), np.array(dates, dtype=np.int64), ref_meta





def run_download(config: Config) -> None:

    if config.download_point and config.download_buffer_km:

        import ee

        lon, lat = config.download_point

        roi = ee.Geometry.Point([lon, lat]).buffer(config.download_buffer_km * 1000).bounds()

    elif config.download_roi:

        import ee

        roi = ee.Geometry.Rectangle(list(config.download_roi))

    else:

        raise ValueError(f"No download geometry configured for site {config.site_id}")



    site_root = os.path.dirname(os.path.normpath(config.fusion_dir))

    out_root = os.path.dirname(site_root)



    download_site(

        site_id=config.site_id,

        roi=roi,

        start_date=config.download_start,

        end_date=config.download_end,

        out_root=out_root,

        overwrite=False,

        max_cloud_pct=config.download_max_cloud,

    )





def run_data_preparation(config: Config) -> str:

    work_dir = config.fusion_dir

    scaled_dir = os.path.join(work_dir, "scaled_modis")

    resampled_dir = os.path.join(work_dir, "resampled_modis")

    coreg_dir = os.path.join(work_dir, "coregistered_modis")

    cropped_dir = os.path.join(work_dir, "cropped_modis")

    os.makedirs(work_dir, exist_ok=True)



    landsat_reference = sorted(glob.glob(os.path.join(config.landsat_bands_dir, "*.tif")))[0]



    scale_modis_to_01_parallel(config.modis_reflectance_dir, scaled_dir)

    resample_modis_folder(scaled_dir, landsat_reference, resampled_dir)

    co_register_images(landsat_reference, resampled_dir, coreg_dir)

    crop_modis_to_landsat(landsat_reference, coreg_dir, cropped_dir)

    _rename_cropped(cropped_dir)

    return landsat_reference





def run_stack_and_save(config: Config, reference_path: str) -> None:

    dataLD, clrLD, Ldates = _load_landsat_stack(config)

    cropped_dir = os.path.join(config.fusion_dir, "cropped_modis")

    dataMD, clrMD, Ddates, _ = _load_modis_stack(cropped_dir, config.modis_mask_dir, reference_path)



    np.save(os.path.join(config.fusion_dir, "dataLD.npy"), dataLD.astype(np.float32))

    np.save(os.path.join(config.fusion_dir, "clrLD.npy"), clrLD.astype(bool))

    np.save(os.path.join(config.fusion_dir, "Ldates.npy"), Ldates)

    np.save(os.path.join(config.fusion_dir, "dataMD.npy"), dataMD.astype(np.float32))

    np.save(os.path.join(config.fusion_dir, "clrMD.npy"), clrMD.astype(bool))

    np.save(os.path.join(config.fusion_dir, "Ddates.npy"), Ddates)





def run_harmonization(config: Config) -> None:

    fusion_dir = config.fusion_dir

    dataLD = np.load(os.path.join(fusion_dir, "dataLD.npy"))

    clrLD = np.load(os.path.join(fusion_dir, "clrLD.npy"))

    Ldates = np.load(os.path.join(fusion_dir, "Ldates.npy"))

    dataMD = np.load(os.path.join(fusion_dir, "dataMD.npy"))

    clrMD = np.load(os.path.join(fusion_dir, "clrMD.npy"))

    Ddates = np.load(os.path.join(fusion_dir, "Ddates.npy"))



    common_dates = sorted(set(Ldates.tolist()) & set(Ddates.tolist()))

    if not common_dates:

        raise RuntimeError("No common Landsat/MODIS dates for harmonization.")



    l_idx = [int(np.where(Ldates == d)[0][0]) for d in common_dates]

    m_idx = [int(np.where(Ddates == d)[0][0]) for d in common_dates]

    _, dataMD_harm = ROBOT_harmoniz(

        dataLD=dataLD[l_idx],

        clrLD=clrLD[l_idx],

        dataMD=dataMD[m_idx].copy(),

        clrMD=clrMD[m_idx],

        Ddates=np.array(common_dates),

        dataM=dataMD.copy(),

        Mdates=Ddates.copy(),

        indexL=np.arange(6),

        indexM=np.arange(6),

    )



    harm_dir = os.path.join(fusion_dir, "harmonization")

    os.makedirs(harm_dir, exist_ok=True)

    np.save(os.path.join(harm_dir, "dataMD.npy"), dataMD_harm.astype(np.float32))

    np.save(os.path.join(harm_dir, "Ddates.npy"), Ddates)





def run_fusion(config: Config, reference_path: str) -> None:

    Ddates = np.load(os.path.join(config.fusion_dir, "harmonization", "Ddates.npy"))

    for date in Ddates:

        main_fusion_workflow(

            fusion_dir=config.fusion_dir,

            target_date=int(date),

            landsat_meta_path=reference_path,

            period_days=config.period_days,

        )





def run_site(config: Config, do_download: bool = False) -> None:

    if do_download:

        run_download(config)

    reference_path = run_data_preparation(config)

    run_stack_and_save(config, reference_path)

    run_harmonization(config)

    run_fusion(config, reference_path)





def main() -> None:

    parser = argparse.ArgumentParser(description="Reflectance fusion v0 pipeline.")

    parser.add_argument("--site-id", required=True)

    parser.add_argument("--landsat-bands-dir", required=True)

    parser.add_argument("--landsat-mask-dir", required=True)

    parser.add_argument("--modis-reflectance-dir", required=True)

    parser.add_argument("--modis-mask-dir", required=True)

    parser.add_argument("--fusion-dir", required=True)

    parser.add_argument("--period-days", type=int, default=120)

    args = parser.parse_args()



    config = Config(

        site_id=args.site_id,

        landsat_bands_dir=args.landsat_bands_dir,

        landsat_mask_dir=args.landsat_mask_dir,

        modis_reflectance_dir=args.modis_reflectance_dir,

        modis_mask_dir=args.modis_mask_dir,

        fusion_dir=args.fusion_dir,

        period_days=args.period_days,

    )

    run_site(config, do_download=False)





if __name__ == "__main__":

    main()

