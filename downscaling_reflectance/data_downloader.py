

"""
data_downloader.py
==================
Downloader for reflectance fusion v0.

Products
--------
- Landsat 8/9 Collection 2 Level-2 surface reflectance
- MODIS MOD09GA.061 daily surface reflectance

Output structure
----------------
<out>/<site_id>/
  landsat/
    bands/  Landsat_bands_{YYYY-MM-DD}.tif
    mask/   Landsat_QA_{YYYY-MM-DD}.tif
  modis/
    reflectance/  MOD09GA.061_sur_refl_doy{YYYYDDD}000000_aid0001.tif
    mask/         MOD09GA.061_state_1km_doy{YYYYDDD}000000_aid0001.tif
"""



from __future__ import annotations



import argparse

import datetime

import io

import os

import sys

import time

import zipfile



import requests

import tqdm



try:

    import ee

except ImportError:

    print("ERROR: earthengine-api not installed. Run: pip install earthengine-api")

    sys.exit(1)



try:

    ee.Initialize(project="ee-sswaad06")

except Exception as exc:

    print(f"GEE initialisation failed: {exc}")

    print("Run 'earthengine authenticate' first, then retry.")

    sys.exit(1)



try:

    import rasterio

    from rasterio.io import MemoryFile

    _HAS_RASTERIO = True

except ImportError:

    _HAS_RASTERIO = False





LANDSAT_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]

MODIS_BANDS = [

    "sur_refl_b03",

    "sur_refl_b04",

    "sur_refl_b01",

    "sur_refl_b02",

    "sur_refl_b06",

    "sur_refl_b07",

]





def _utm_epsg(lon: float, lat: float) -> str:

    zone = int((lon + 180) / 6) + 1

    return f"EPSG:{32600 + zone}" if lat >= 0 else f"EPSG:{32700 + zone}"





def _merge_zip_bands(zip_bytes: bytes, dst_path: str) -> None:

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:

        tif_names = sorted(n for n in zf.namelist() if n.lower().endswith(".tif"))

        if not tif_names:

            raise ValueError("ZIP contains no TIFF files")



        if len(tif_names) == 1 or not _HAS_RASTERIO:

            with open(dst_path, "wb") as f:

                f.write(zf.read(tif_names[0]))

            return



        arrays = []

        profile = None

        for name in tif_names:

            with MemoryFile(zf.read(name)) as mf:

                with mf.open() as src:

                    arrays.append(src.read(1))

                    if profile is None:

                        profile = src.profile.copy()



        profile.update(count=len(arrays))

        with rasterio.open(dst_path, "w", **profile) as dst:

            for idx, arr in enumerate(arrays, start=1):

                dst.write(arr, idx)





def download_band(image, roi, dst_path: str, scale: int, crs: str, overwrite: bool = False) -> bool:

    if not overwrite and os.path.isfile(dst_path):

        return True



    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)



    for attempt in range(1, 4):

        try:

            url = image.getDownloadURL({

                "scale": scale,

                "crs": crs,

                "region": roi,

                "format": "GEO_TIFF",

            })

            resp = requests.get(url, stream=True, timeout=120)

            if resp.status_code != 200:

                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")



            content_type = resp.headers.get("Content-Type", "")

            if "zip" in content_type or resp.content[:2] == b"PK":

                _merge_zip_bands(resp.content, dst_path)

            else:

                with open(dst_path, "wb") as f:

                    f.write(resp.content)

            return True

        except Exception as exc:

            if attempt == 3:

                print(f"      [FAIL] {os.path.basename(dst_path)}: {exc}")

                return False

            time.sleep(5 * attempt)

    return False





def _landsat_cloud_mask(image):

    qa = image.select("QA_PIXEL")

    return (

        qa.bitwiseAnd(1 << 1).eq(0)

        .And(qa.bitwiseAnd(1 << 2).eq(0))

        .And(qa.bitwiseAnd(1 << 3).eq(0))

        .And(qa.bitwiseAnd(1 << 4).eq(0))

    )





def _modis_clear_mask(image):

    state = image.select("state_1km")

    cloud_state = state.bitwiseAnd(3).eq(0)

    cloud_shadow = state.bitwiseAnd(1 << 2).eq(0)

    cirrus = state.rightShift(8).bitwiseAnd(3).lte(1)

    return cloud_state.And(cloud_shadow).And(cirrus)





def build_landsat_collection(roi, start_date: str, end_date: str, max_cloud_pct: float = 90.0):

    def prepare(img):

        mask = _landsat_cloud_mask(img)

        optical = (

            img.select(LANDSAT_BANDS)

            .multiply(0.0000275)

            .add(-0.2)

            .clamp(0, 1)

            .updateMask(mask)

        )

        qa = img.select("QA_PIXEL")

        return ee.Image.cat([optical, qa]).copyProperties(

            img, ["system:time_start", "system:index", "CLOUD_COVER", "SPACECRAFT_ID"]

        )



    l8 = (

        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")

        .filterBounds(roi)

        .filterDate(start_date, end_date)

        .filter(ee.Filter.lt("CLOUD_COVER", max_cloud_pct))

    )

    l9 = (

        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")

        .filterBounds(roi)

        .filterDate(start_date, end_date)

        .filter(ee.Filter.lt("CLOUD_COVER", max_cloud_pct))

    )

    return l8.merge(l9).sort("system:time_start").map(prepare)





def build_modis_collection(roi, start_date: str, end_date: str):

    def prepare(img):

        mask = _modis_clear_mask(img)

        reflectance = (

            img.select(MODIS_BANDS)

            .updateMask(mask)

        )

        qc = img.select("state_1km")

        return ee.Image.cat([reflectance, qc]).copyProperties(

            img, ["system:time_start", "system:index"]

        )



    return (

        ee.ImageCollection("MODIS/061/MOD09GA")

        .filterBounds(roi)

        .filterDate(start_date, end_date)

        .sort("system:time_start")

        .map(prepare)

    )





def download_site(

    site_id: str,

    roi,

    start_date: str,

    end_date: str,

    out_root: str = "./data",

    overwrite: bool = False,

    max_cloud_pct: float = 90.0,

) -> None:

    centroid = roi.centroid(maxError=1).getInfo()["coordinates"]

    crs = _utm_epsg(centroid[0], centroid[1])



    base = os.path.join(out_root, site_id)

    ld_bands = os.path.join(base, "landsat", "bands")

    ld_mask = os.path.join(base, "landsat", "mask")

    md_reflectance = os.path.join(base, "modis", "reflectance")

    md_mask = os.path.join(base, "modis", "mask")

    for path in (ld_bands, ld_mask, md_reflectance, md_mask):

        os.makedirs(path, exist_ok=True)



    print(f"\n{'-' * 60}")

    print(f"  Landsat SR [{start_date} -> {end_date}]")

    print(f"{'-' * 60}")

    ls_col = build_landsat_collection(roi, start_date, end_date, max_cloud_pct=max_cloud_pct)

    ls_info = ls_col.getInfo()["features"]

    print(f"  Found {len(ls_info)} Landsat scenes.")



    for feat in tqdm.tqdm(ls_info, desc="  Landsat", unit="scene"):

        props = feat["properties"]

        ts_ms = props["system:time_start"]

        sys_index = props["system:index"]

        date_str = datetime.datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d")

        image = ls_col.filter(ee.Filter.eq("system:index", sys_index)).first()



        bands_ok = download_band(

            image.select(LANDSAT_BANDS),

            roi,

            os.path.join(ld_bands, f"Landsat_bands_{date_str}.tif"),

            scale=30,

            crs=crs,

            overwrite=overwrite,

        )

        mask_ok = download_band(

            image.select("QA_PIXEL"),

            roi,

            os.path.join(ld_mask, f"Landsat_QA_{date_str}.tif"),

            scale=30,

            crs=crs,

            overwrite=overwrite,

        )

        if not (bands_ok and mask_ok):

            print(f"    [WARN] incomplete Landsat download for {date_str}")



    print(f"\n{'-' * 60}")

    print(f"  MODIS Reflectance [{start_date} -> {end_date}]")

    print(f"{'-' * 60}")

    mod_col = build_modis_collection(roi, start_date, end_date)

    mod_info = mod_col.getInfo()["features"]

    print(f"  Found {len(mod_info)} MODIS scenes.")



    for feat in tqdm.tqdm(mod_info, desc="  MODIS", unit="scene"):

        props = feat["properties"]

        ts_ms = props["system:time_start"]

        sys_index = props["system:index"]

        date_obj = datetime.datetime.fromtimestamp(ts_ms / 1000)

        doy = date_obj.strftime("%Y%j")

        image = mod_col.filter(ee.Filter.eq("system:index", sys_index)).first()



        ref_ok = download_band(

            image.select(MODIS_BANDS),

            roi,

            os.path.join(md_reflectance, f"MOD09GA.061_sur_refl_doy{doy}000000_aid0001.tif"),

            scale=500,

            crs=crs,

            overwrite=overwrite,

        )

        qc_ok = download_band(

            image.select("state_1km"),

            roi,

            os.path.join(md_mask, f"MOD09GA.061_state_1km_doy{doy}000000_aid0001.tif"),

            scale=1000,

            crs=crs,

            overwrite=overwrite,

        )

        if not (ref_ok and qc_ok):

            print(f"    [WARN] incomplete MODIS download for {doy}")





def main() -> None:

    parser = argparse.ArgumentParser(description="Reflectance fusion v0 downloader.")

    parser.add_argument("--site-id", required=True)

    parser.add_argument("--start", required=True)

    parser.add_argument("--end", required=True)

    parser.add_argument("--out", default="./data")

    parser.add_argument("--roi", help="xmin,ymin,xmax,ymax")

    parser.add_argument("--point", help="lon,lat")

    parser.add_argument("--buffer", type=float, help="Buffer in km")

    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--max-cloud", type=float, default=90.0)

    args = parser.parse_args()



    if args.point and args.buffer:

        lon, lat = map(float, args.point.split(","))

        roi = ee.Geometry.Point([lon, lat]).buffer(args.buffer * 1000).bounds()

    elif args.roi:

        coords = list(map(float, args.roi.split(",")))

        roi = ee.Geometry.Rectangle(coords)

    else:

        raise SystemExit("Provide either --roi or --point with --buffer.")



    download_site(

        site_id=args.site_id,

        roi=roi,

        start_date=args.start,

        end_date=args.end,

        out_root=args.out,

        overwrite=args.overwrite,

        max_cloud_pct=args.max_cloud,

    )





if __name__ == "__main__":

    main()

