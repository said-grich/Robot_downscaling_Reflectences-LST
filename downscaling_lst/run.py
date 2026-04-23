"""
run.py
------
Multi-site runner for LST Downscaling v0.

HOW TO USE
----------
1. Edit the SITES list below — one entry per site.
2. Each site entry is a dict with at minimum:
     name, landsat_dir, modis_dir, output_dir,
     landsat_pattern, modis_pattern,
     landsat_date_fmt, modis_date_fmt
3. Run:
     python run.py                    ← all sites
     python run.py --sites lghaba     ← single site

FOLDER STRUCTURE (recommended)
-------------------------------
data/
 <site_name>/
    landsat/     ← Landsat LST .tif files
    modis/       ← MODIS / S3 LST .tif files
    output/      ← downscaled results appear here
"""



import argparse

import traceback

from downscaling_lst_v0 import Config, run_downscaling















SHARED_PARAMS = dict(

    lst_valid_min    = 250.0,

    lst_valid_max    = 340.0,

    period_days      = 150,

    bSize            = 20,

    step             = 5,

    ROBOT_beta       = 1.0,

    ROBOT_lambda1    = 3.0,

    harmoniz_series_minVal = 200,

    harmoniz_pair_minVal   = 50,

)













SITES = [











    dict(

        name             = "lghaba",



        landsat_dir      = "data/lghaba/Lghaba 2025_LST/Landsat_LST/",

        modis_dir        = "data/lghaba/Lghaba 2025_LST/Modis/",

        output_dir       = "data/lghaba/output/",

        landsat_pattern  = "Landsat_LST_{date}.tif",

        modis_pattern    = "MOD11A1.061_LST_Day_1km_doy{date}000000_aid0001.tif",

        landsat_date_fmt = "%Y-%m-%d",

        modis_date_fmt   = "%Y%j",

        modis_scale_factor = 0.02,

        modis_qc_dir     = "data/lghaba/mask_modis/",

        modis_qc_pattern = "MOD11A1.061_QC_Day_doy{date}000000_aid0001.tif",





        site_id            = "lghaba",

        download_point     = (-6.5, 33.5),

        download_buffer_km = 10.0,

        download_start     = "2024-01-01",

        download_end       = "2025-12-31",

        download_max_cloud = 90.0,

        gee_project        = "ee-sswaad06",

    ),





    dict(

        name             = "agdal",



        landsat_dir      = "data/agdal/landsat/LST/",

        modis_dir        = "data/agdal/modis/LST/",

        output_dir       = "data/agdal/output/",

        landsat_pattern  = "Landsat_LST_{date}.tif",

        modis_pattern    = "MOD11A1.061_LST_Day_1km_doy{date}000000_aid0001.tif",

        landsat_date_fmt = "%Y-%m-%d",

        modis_date_fmt   = "%Y%j",

        modis_scale_factor = 0.02,

        modis_qc_dir     = "data/agdal/modis/mask/",

        modis_qc_pattern = "MOD11A1.061_QC_Day_doy{date}000000_aid0001.tif",



        download_point     = (-7.9767320028418, 31.600127453254373),

        download_buffer_km = 5.0,

        download_start     = "2024-01-01",

        download_end       = "2025-12-31",

        download_max_cloud = 90.0,

        gee_project        = "ee-sswaad06",

    ),





    dict(

        name             = "elghaba_5km",

        landsat_dir      = "data/elghaba_5km/landsat/LST/",

        modis_dir        = "data/elghaba_5km/modis/LST/",

        output_dir       = "data/elghaba_5km/output/",

        landsat_pattern  = "Landsat_LST_{date}.tif",

        modis_pattern    = "MOD11A1.061_LST_Day_1km_doy{date}000000_aid0001.tif",

        landsat_date_fmt = "%Y-%m-%d",

        modis_date_fmt   = "%Y%j",

        modis_scale_factor = 0.02,

        modis_qc_dir     = "data/elghaba_5km/modis/mask/",

        modis_qc_pattern = "MOD11A1.061_QC_Day_doy{date}000000_aid0001.tif",



        download_point     = (-7.679541667065138, 31.663278666536073),

        download_buffer_km = 7.5,

        download_start     = "2024-01-01",

        download_end       = "2025-12-31",

        download_max_cloud = 90.0,

        gee_project        = "ee-sswaad06",

    ),





    dict(

        name             = "chichawa",

        landsat_dir      = "data/chichawa/landsat/LST/",

        modis_dir        = "data/chichawa/modis/LST/",

        output_dir       = "data/chichawa/output/",

        landsat_pattern  = "Landsat_LST_{date}.tif",

        modis_pattern    = "MOD11A1.061_LST_Day_1km_doy{date}000000_aid0001.tif",

        landsat_date_fmt = "%Y-%m-%d",

        modis_date_fmt   = "%Y%j",

        modis_scale_factor = 0.02,

        modis_qc_dir     = "data/chichawa/modis/mask/",

        modis_qc_pattern = "MOD11A1.061_QC_Day_doy{date}000000_aid0001.tif",



        download_point     = (-8.651776667052843, 31.427240424463648),

        download_buffer_km = 2.25,

        download_start     = "2016-01-01",

        download_end       = "2018-12-31",

        download_max_cloud = 90.0,

        gee_project        = "ee-sswaad06",



        loo_seasonal_n     = 2,

    ),





























]













def _build_config(site_def: dict) -> Config:

    """Merge shared params with a site definition → Config object."""

    params = {**SHARED_PARAMS, **site_def}



    params.setdefault("site_id", params.get("name"))

    params.pop("name", None)

    return Config(**params)





def run_all(sites_filter: list) -> None:

    results = {}



    for site_def in SITES:

        name = site_def["name"]

        if sites_filter and name not in sites_filter:

            print(f"[skip]  {name}")

            continue



        print(f"\n{'='*60}")

        print(f"  Processing site: {name}")

        print(f"{'='*60}")



        try:

            config = _build_config(site_def)

            run_downscaling(config)

            results[name] = "OK"

        except KeyboardInterrupt:

            print(f"\n  Interrupted by user.")

            results[name] = "INTERRUPTED"

            break

        except Exception:

            results[name] = "FAILED"

            traceback.print_exc()





    print(f"\n{'='*60}")

    print("  Summary")

    print(f"{'='*60}")

    for name, status in results.items():

        mark = "OK" if status == "OK" else status

        print(f"  {'v' if status=='OK' else 'x'}  {name:<20}  {mark}")



    failed = [n for n, s in results.items() if s not in ("OK", "INTERRUPTED")]

    if failed:

        print(f"\n  Failed: {', '.join(failed)}")

    elif results and all(s == "OK" for s in results.values()):

        print("\n  All sites completed successfully.")





def main() -> None:

    parser = argparse.ArgumentParser(

        description="LST Downscaling v1 — multi-site runner.",

        formatter_class=argparse.ArgumentDefaultsHelpFormatter,

    )

    parser.add_argument(

        "--sites", nargs="*", default=None, metavar="NAME",

        help="Site names to process (space-separated). Omit to run all sites.",

    )

    args = parser.parse_args()

    run_all(args.sites or [])





if __name__ == "__main__":

    main()

