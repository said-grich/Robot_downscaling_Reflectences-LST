

"""
data_downloader.py  —  LST Downscaling v1
==========================================
Downloads Landsat 8/9 and MODIS MOD11A1 data via Google Earth Engine.

Output structure

  <out>/<site_id>/
    landsat/
      LST/     Landsat_LST_{YYYY-MM-DD}.tif      (Kelvin, cloud-masked)
      bands/   Landsat_bands_{YYYY-MM-DD}.tif     (SR B1-B7, skipped with --no-bands)
      mask/    Landsat_QA_{YYYY-MM-DD}.tif        (raw QA_PIXEL)
    modis/
      LST/     MOD11A1.061_LST_Day_1km_doy{DOY}000000_aid0001.tif   (raw uint16)
      mask/    MOD11A1.061_QC_Day_doy{DOY}000000_aid0001.tif         (raw QC_Day)

  These paths map directly into run.py:
      landsat_dir  = "<out>/<site_id>/landsat/LST/"
      modis_dir    = "<out>/<site_id>/modis/LST/"
      modis_qc_dir = "<out>/<site_id>/modis/mask/"

ROI modes

  --point lon,lat --buffer <km>    point + circular buffer → bounding box
  --roi   xmin,ymin,xmax,ymax      explicit bbox in WGS-84 decimal degrees

USAGE

  # Point + buffer (10 km around Lghaba):
  python data_downloader.py \\
      --site-id lghaba \\
      --point -6.5,33.5 --buffer 10 \\
      --start 2024-01-01 --end 2025-12-31

  # Explicit bounding box:
  python data_downloader.py \\
      --site-id lghaba \\
      --roi -6.8,33.2,-6.2,33.8 \\
      --start 2024-01-01 --end 2025-12-31

  # Skip spectral bands (pipeline only needs LST):
  python data_downloader.py ... --no-bands

  # Re-download even if files already exist:
  python data_downloader.py ... --overwrite
"""



from __future__ import annotations



import io

import os

import sys

import time

import zipfile

import argparse

import datetime

import traceback



import requests

import tqdm





try:

    import ee

except ImportError:

    print("ERROR: earthengine-api not installed.  Run: pip install earthengine-api")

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













def _utm_epsg(lon: float, lat: float) -> str:

    """
    Return the EPSG code string for the UTM zone that contains (lon, lat).

    Using a projected metric CRS (UTM) instead of EPSG:4326 ensures that
    'scale=30' in GEE means exactly 30 m × 30 m per pixel — geographic
    coordinates have non-square pixels whose degree-size varies with latitude,
    which can produce slightly non-square images (e.g. 149×153 instead of 150×150).

    Examples
    --------
    Morocco at (-7.7°, 31.6°)  →  "EPSG:32629"  (WGS 84 / UTM zone 29N)
    """

    zone = int((lon + 180) / 6) + 1

    if lat >= 0:

        return f"EPSG:{32600 + zone}"

    else:

        return f"EPSG:{32700 + zone}"













def _landsat_cloud_mask(image):

    """
    Per-pixel cloud mask for Landsat Collection 2 Level-2.
    Rejects dilated cloud, cirrus, cloud, and cloud shadow (QA_PIXEL bits 1-4).
    """

    qa = image.select("QA_PIXEL")

    mask = (

        qa.bitwiseAnd(1 << 1).eq(0)

         .And(qa.bitwiseAnd(1 << 2).eq(0))

         .And(qa.bitwiseAnd(1 << 3).eq(0))

         .And(qa.bitwiseAnd(1 << 4).eq(0))

    )

    return mask





def _modis_cloud_mask(image):

    """
    Per-pixel quality mask for MODIS MOD11A1 QC_Day band.
    Accepts mandatory QA 00 (good) and 01 (marginal); rejects 10 (cloud) and 11.
    """

    qc = image.select("QC_Day")

    return qc.bitwiseAnd(3).lte(1)





def build_landsat_collection(roi, start_date: str, end_date: str,

                              max_cloud_pct: float = 90.0):

    """
    Combined Landsat 8 + 9 Collection 2 Level-2 collection.

    Using max_cloud_pct=90 (instead of the usual 80) to maximise the number
    of scenes available for download.  Per-pixel cloud masking is applied
    regardless, so partially cloudy scenes still contribute valid pixels.

    Returns an ImageCollection where each image has three separate band groups:
      LST_K   — ST_B10 scaled to Kelvin          (single float band)
      SR_B1…7 — surface-reflectance optical bands (7 bands, if requested)
      QA_PIXEL — raw quality flags                (single uint16 band)
    """

    def prepare(img):

        mask = _landsat_cloud_mask(img)





        lst = (img.select("ST_B10")

                  .multiply(0.00341802)

                  .add(149.0)

                  .rename("LST_K")

                  .updateMask(mask))





        optical = (img.select(["SR_B1","SR_B2","SR_B3","SR_B4","SR_B5","SR_B6","SR_B7"])

                      .multiply(0.0000275).add(-0.2).clamp(0, 1)

                      .updateMask(mask))



        qa = img.select("QA_PIXEL")



        return (ee.Image.cat([lst, optical, qa])

                  .copyProperties(img, ["system:time_start", "system:index",

                                        "CLOUD_COVER", "SPACECRAFT_ID"]))



    l8 = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")

            .filterBounds(roi)

            .filterDate(start_date, end_date)

            .filter(ee.Filter.lt("CLOUD_COVER", max_cloud_pct)))



    l9 = (ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")

            .filterBounds(roi)

            .filterDate(start_date, end_date)

            .filter(ee.Filter.lt("CLOUD_COVER", max_cloud_pct)))



    return l8.merge(l9).sort("system:time_start").map(prepare)





def build_modis_collection(roi, start_date: str, end_date: str):

    """
    MODIS MOD11A1.061 daily LST collection.

    Bands downloaded per scene:
      LST_Day_1km   — raw uint16, quality-masked  (pipeline: scale×0.02 → K)
      QC_Day        — raw QC bits                 (pipeline: cloud mask)
      Day_view_angle — raw uint8, NO mask          (analysis: VZA 0–130°, offset −65)
      Day_view_time  — raw uint8, NO mask          (analysis: local time ×0.1 h)
      Clear_day_cov  — raw uint16, NO mask         (analysis: clear-sky fraction ×0.0005)
    """

    def prepare(img):

        mask  = _modis_cloud_mask(img)

        lst   = img.select("LST_Day_1km").updateMask(mask)

        qc    = img.select("QC_Day")



        vza   = img.select("Day_view_angle")

        vtime = img.select("Day_view_time")

        clrcov= img.select("Clear_day_cov")

        return (ee.Image.cat([lst, qc, vza, vtime, clrcov])

                  .copyProperties(img, ["system:time_start", "system:index"]))



    return (ee.ImageCollection("MODIS/061/MOD11A1")

              .filterBounds(roi)

              .filterDate(start_date, end_date)

              .sort("system:time_start")

              .map(prepare))













def _merge_zip_bands(zip_bytes: bytes, dst_path: str) -> None:

    """
    GEE returns a ZIP of per-band GeoTIFFs for multi-band images.
    Merge them into a single multi-band GeoTIFF with rasterio.
    Falls back to saving the first band only if rasterio is unavailable.
    """

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:

        tif_names = sorted(n for n in z.namelist() if n.lower().endswith(".tif"))



        if not tif_names:

            raise ValueError("ZIP contains no .tif files")



        if len(tif_names) == 1 or not _HAS_RASTERIO:

            with open(dst_path, "wb") as f:

                f.write(z.read(tif_names[0]))

            return





        arrays = []

        profile = None

        for name in tif_names:

            with MemoryFile(z.read(name)) as mf:

                with mf.open() as ds:

                    arrays.append(ds.read(1))

                    if profile is None:

                        profile = ds.profile.copy()



        profile.update(count=len(arrays), compress="lzw")

        with rasterio.open(dst_path, "w", **profile) as dst:

            for band_i, arr in enumerate(arrays, start=1):

                dst.write(arr, band_i)





def download_band(image, roi, dst_path: str, scale: int,

                  crs: str = "EPSG:4326",

                  overwrite: bool = False,

                  max_retries: int = 3,

                  retry_delay: float = 5.0) -> bool:

    """
    Download a single GEE image (one or several bands) to *dst_path*.

    crs: coordinate reference system for the output GeoTIFF.
         Use a projected UTM CRS (e.g. "EPSG:32629") to guarantee square
         pixels — with EPSG:4326 the pixel count may differ in X vs Y
         because degrees are not metric.

    Returns True on success, False on failure.
    Skips if *dst_path* already exists and *overwrite* is False.
    """

    if not overwrite and os.path.isfile(dst_path):

        return True



    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)



    for attempt in range(1, max_retries + 1):

        try:

            url = image.getDownloadURL({

                "scale":  scale,

                "crs":    crs,

                "region": roi,

                "format": "GEO_TIFF",

            })



            resp = requests.get(url, stream=True, timeout=120)

            if resp.status_code != 200:

                raise RuntimeError(

                    f"HTTP {resp.status_code}: {resp.text[:200]}"

                )



            content = resp.content

            content_type = resp.headers.get("Content-Type", "")



            if "zip" in content_type or content[:2] == b"PK":

                _merge_zip_bands(content, dst_path)

            else:

                with open(dst_path, "wb") as f:

                    f.write(content)

            return True



        except Exception as exc:

            if attempt < max_retries:

                time.sleep(retry_delay * attempt)

            else:

                print(f"      [FAIL after {max_retries} attempts] {os.path.basename(dst_path)}: {exc}")

                return False



    return False













def download_site(

    site_id:        str,

    roi,

    start_date:     str,

    end_date:       str,

    out_root:       str   = "./data",

    include_bands:  bool  = True,

    include_mask:   bool  = True,

    include_modis_aux: bool = True,

    overwrite:      bool  = False,

    max_cloud_pct:  float = 90.0,

) -> None:

    """
    Download all Landsat and MODIS data for one site into the standard
    folder structure expected by run.py.

    Folder layout

    <out_root>/<site_id>/
      landsat/LST/        ← pipeline: landsat_dir
      landsat/bands/      ← optional spectral bands
      landsat/mask/       ← optional QA_PIXEL
      modis/LST/          ← pipeline: modis_dir
      modis/mask/         ← pipeline: modis_qc_dir
      modis/view_angle/   ← Day_view_angle (VZA, raw uint8, offset −65°)
      modis/view_time/    ← Day_view_time  (local time ×0.1 h, raw uint8)
      modis/clear_cov/    ← Clear_day_cov  (clear-sky fraction ×0.0005, raw uint16)
    """



    centroid  = roi.centroid(maxError=1).getInfo()["coordinates"]

    utm_crs   = _utm_epsg(centroid[0], centroid[1])

    print(f"  CRS: {utm_crs}  (auto-detected from centroid {centroid[0]:.4f}, {centroid[1]:.4f})")



    base       = os.path.join(out_root, site_id)

    ld_lst     = os.path.join(base, "landsat", "LST")

    ld_bands   = os.path.join(base, "landsat", "bands")

    ld_mask    = os.path.join(base, "landsat", "mask")

    md_lst     = os.path.join(base, "modis",   "LST")

    md_mask    = os.path.join(base, "modis",   "mask")

    md_vza     = os.path.join(base, "modis",   "view_angle")

    md_vtime   = os.path.join(base, "modis",   "view_time")

    md_clrcov  = os.path.join(base, "modis",   "clear_cov")



    for d in [ld_lst, md_lst, md_mask]:

        os.makedirs(d, exist_ok=True)

    if include_bands:

        os.makedirs(ld_bands, exist_ok=True)

    if include_mask:

        os.makedirs(ld_mask, exist_ok=True)

    if include_modis_aux:

        for d in [md_vza, md_vtime, md_clrcov]:

            os.makedirs(d, exist_ok=True)





    print(f"\n{''*60}")

    print(f"  Landsat 8+9  [{start_date} → {end_date}]  max cloud={max_cloud_pct}%")

    print(f"{''*60}")



    ls_col  = build_landsat_collection(roi, start_date, end_date, max_cloud_pct)

    ls_info = ls_col.getInfo()["features"]

    print(f"  Found {len(ls_info)} Landsat scenes.")



    n_ok = n_skip = n_fail = 0

    for feat in tqdm.tqdm(ls_info, desc="  Landsat", unit="scene"):

        props     = feat["properties"]

        ts_ms     = props["system:time_start"]

        sys_index = props["system:index"]

        date_str  = datetime.datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d")

        cloud_pct = props.get("CLOUD_COVER", "?")

        sensor    = props.get("SPACECRAFT_ID", "")



        img = ls_col.filter(ee.Filter.eq("system:index", sys_index)).first()

        if img is None:

            n_fail += 1

            continue



        tqdm.tqdm.write(

            f"    {date_str}  {sensor}  cloud={cloud_pct:.1f}%"

            if isinstance(cloud_pct, float) else

            f"    {date_str}  {sensor}"

        )





        ok = download_band(

            img.select("LST_K"), roi,

            os.path.join(ld_lst, f"Landsat_LST_{date_str}.tif"),

            scale=30, crs=utm_crs, overwrite=overwrite,

        )





        if include_bands and ok:

            download_band(

                img.select(["SR_B1","SR_B2","SR_B3","SR_B4","SR_B5","SR_B6","SR_B7"]),

                roi,

                os.path.join(ld_bands, f"Landsat_bands_{date_str}.tif"),

                scale=30, crs=utm_crs, overwrite=overwrite,

            )





        if include_mask and ok:

            download_band(

                img.select("QA_PIXEL"), roi,

                os.path.join(ld_mask, f"Landsat_QA_{date_str}.tif"),

                scale=30, crs=utm_crs, overwrite=overwrite,

            )



        if ok:

            n_ok += 1

        else:

            n_fail += 1



    print(f"\n  Landsat done:  {n_ok} downloaded,  {n_fail} failed.")





    print(f"\n{''*60}")

    print(f"  MODIS MOD11A1  [{start_date} → {end_date}]")

    print(f"{''*60}")



    md_col  = build_modis_collection(roi, start_date, end_date)

    md_info = md_col.getInfo()["features"]

    print(f"  Found {len(md_info)} MODIS scenes.")



    n_ok = n_fail = 0

    for feat in tqdm.tqdm(md_info, desc="  MODIS  ", unit="scene"):

        props     = feat["properties"]

        ts_ms     = props["system:time_start"]

        sys_index = props["system:index"]

        date_obj  = datetime.datetime.fromtimestamp(ts_ms / 1000)

        doy_str   = date_obj.strftime("%Y%j")



        img = md_col.filter(ee.Filter.eq("system:index", sys_index)).first()

        if img is None:

            n_fail += 1

            continue





        ok1 = download_band(

            img.select("LST_Day_1km"), roi,

            os.path.join(md_lst, f"MOD11A1.061_LST_Day_1km_doy{doy_str}000000_aid0001.tif"),

            scale=1000, crs=utm_crs, overwrite=overwrite,

        )





        ok2 = download_band(

            img.select("QC_Day"), roi,

            os.path.join(md_mask, f"MOD11A1.061_QC_Day_doy{doy_str}000000_aid0001.tif"),

            scale=1000, crs=utm_crs, overwrite=overwrite,

        )





        if include_modis_aux:



            download_band(

                img.select("Day_view_angle"), roi,

                os.path.join(md_vza,    f"MOD11A1.061_Day_view_angle_doy{doy_str}000000_aid0001.tif"),

                scale=1000, crs=utm_crs, overwrite=overwrite,

            )



            download_band(

                img.select("Day_view_time"), roi,

                os.path.join(md_vtime,  f"MOD11A1.061_Day_view_time_doy{doy_str}000000_aid0001.tif"),

                scale=1000, crs=utm_crs, overwrite=overwrite,

            )



            download_band(

                img.select("Clear_day_cov"), roi,

                os.path.join(md_clrcov, f"MOD11A1.061_Clear_day_cov_doy{doy_str}000000_aid0001.tif"),

                scale=1000, crs=utm_crs, overwrite=overwrite,

            )



        if ok1 and ok2:

            n_ok += 1

        else:

            n_fail += 1



    print(f"\n  MODIS done:  {n_ok} downloaded,  {n_fail} failed.")





    print(f"\n{''*60}")

    print(f"  Site: {site_id}  →  {base}")

    print(f"{''*60}")

    print(f"  landsat_dir        = \"{ld_lst}/\"")

    print(f"  modis_dir          = \"{md_lst}/\"")

    print(f"  modis_qc_dir       = \"{md_mask}/\"")

    if include_modis_aux:

        print(f"  modis_vza_dir      = \"{md_vza}/\"   # Day_view_angle (raw − 65 = deg)")

        print(f"  modis_vtime_dir    = \"{md_vtime}/\"  # Day_view_time  (raw × 0.1 = h)")

        print(f"  modis_clrcov_dir   = \"{md_clrcov}/\" # Clear_day_cov  (raw × 0.0005)")

    print(f"\n  Add these paths to run.py SITES to use with the pipeline.")













def main() -> None:

    parser = argparse.ArgumentParser(

        description="Download Landsat 8/9 + MODIS MOD11A1 data via GEE.",

        formatter_class=argparse.RawDescriptionHelpFormatter,

        epilog="""
Examples

  # Point + 10 km buffer:
  python data_downloader.py \\
      --site-id lghaba --point -6.5,33.5 --buffer 10 \\
      --start 2024-01-01 --end 2025-12-31

  # Bounding box (lon_min,lat_min,lon_max,lat_max):
  python data_downloader.py \\
      --site-id lghaba --roi -6.8,33.2,-6.2,33.8 \\
      --start 2024-01-01 --end 2025-12-31 --no-bands
""",

    )





    roi_group = parser.add_mutually_exclusive_group(required=True)

    roi_group.add_argument(

        "--point", metavar="LON,LAT",

        help="Centre point as longitude,latitude (decimal degrees).",

    )

    roi_group.add_argument(

        "--roi", metavar="XMIN,YMIN,XMAX,YMAX",

        help="Bounding box in WGS-84 decimal degrees.",

    )



    parser.add_argument(

        "--buffer", type=float, default=None, metavar="KM",

        help="Buffer radius in kilometres around --point.  Required with --point.",

    )





    parser.add_argument("--start", required=True, metavar="YYYY-MM-DD",

                        help="Start date (inclusive).")

    parser.add_argument("--end",   required=True, metavar="YYYY-MM-DD",

                        help="End date (inclusive).")





    parser.add_argument("--site-id", required=True, metavar="NAME",

                        help="Site name — used as the top-level output folder.")

    parser.add_argument("--out", default="./data", metavar="DIR",

                        help="Root output directory (default: ./data).")





    parser.add_argument(

        "--no-bands", action="store_true",

        help="Skip downloading Landsat spectral bands (B1-B7). "

             "The pipeline only needs LST, so this is faster.",

    )

    parser.add_argument(

        "--no-mask", action="store_true",

        help="Skip downloading the Landsat QA_PIXEL mask.",

    )

    parser.add_argument(

        "--max-cloud", type=float, default=90.0, metavar="PCT",

        help="Maximum scene-level cloud cover %% for Landsat (default 90). "

             "Per-pixel masking is applied regardless — higher values give "

             "more scenes and therefore more valid pixels.",

    )

    parser.add_argument(

        "--no-modis-aux", action="store_true",

        help="Skip auxiliary MODIS layers (Day_view_angle, Day_view_time, "

             "Clear_day_cov).  Download only LST + QC.",

    )

    parser.add_argument(

        "--overwrite", action="store_true",

        help="Re-download files that already exist on disk.",

    )

    parser.add_argument(

        "--project", default="ee-sswaad06", metavar="ID",

        help="GEE cloud project ID (default: ee-sswaad06).",

    )



    args = parser.parse_args()





    try:

        ee.Initialize(project=args.project)

    except Exception as exc:

        print(f"GEE initialisation failed for project '{args.project}': {exc}")

        sys.exit(1)





    if args.point:

        if args.buffer is None:

            parser.error("--buffer KM is required when using --point")

        lon, lat = [float(v.strip()) for v in args.point.split(",")]

        buffer_m = args.buffer * 1000.0

        roi = ee.Geometry.Point([lon, lat]).buffer(buffer_m).bounds()

        print(f"ROI: point ({lon}, {lat}) + {args.buffer} km buffer "

              f"({buffer_m:.0f} m)")

    else:

        coords = [float(v.strip()) for v in args.roi.split(",")]

        if len(coords) != 4:

            parser.error("--roi expects exactly 4 values: xmin,ymin,xmax,ymax")

        xmin, ymin, xmax, ymax = coords

        roi = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax])

        print(f"ROI: bbox [{xmin}, {ymin}, {xmax}, {ymax}]")





    try:

        download_site(

            site_id           = args.site_id,

            roi               = roi,

            start_date        = args.start,

            end_date          = args.end,

            out_root          = args.out,

            include_bands     = not args.no_bands,

            include_mask      = not args.no_mask,

            include_modis_aux = not args.no_modis_aux,

            overwrite         = args.overwrite,

            max_cloud_pct     = args.max_cloud,

        )

    except KeyboardInterrupt:

        print("\nInterrupted by user.")

        sys.exit(1)

    except Exception:

        traceback.print_exc()

        sys.exit(1)





if __name__ == "__main__":

    main()

