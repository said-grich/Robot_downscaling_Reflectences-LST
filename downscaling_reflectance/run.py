

"""
run.py
------
Multi-site runner for reflectance fusion v0.
"""



from __future__ import annotations



import argparse

import traceback



from pipeline import Config, run_site





SITES = [

    dict(

        site_id="lghaba",

        landsat_bands_dir="data/lghaba/landsat/bands/",

        landsat_mask_dir="data/lghaba/landsat/mask/",

        modis_reflectance_dir="data/lghaba/modis/reflectance/",

        modis_mask_dir="data/lghaba/modis/mask/",

        fusion_dir="data/lghaba/fusion/",

        download_point=(-7.679667736721797, 31.663300450854607),

        download_buffer_km=3.0,

        download_start="2023-01-01",

        download_end="2025-12-31",

        download_max_cloud=90.0,

        period_days=120,

    ),

    dict(

        site_id="agdal",

        landsat_bands_dir="data/agdal/landsat/bands/",

        landsat_mask_dir="data/agdal/landsat/mask/",

        modis_reflectance_dir="data/agdal/modis/reflectance/",

        modis_mask_dir="data/agdal/modis/mask/",

        fusion_dir="data/agdal/fusion/",

        download_point=(-7.9767320028418, 31.600127453254373),

        download_buffer_km=3.0,

        download_start="2023-01-01",

        download_end="2025-12-31",

        download_max_cloud=90.0,

        period_days=120,

    ),

    dict(

        site_id="chichawa",

        landsat_bands_dir="data/chichawa/landsat/bands/",

        landsat_mask_dir="data/chichawa/landsat/mask/",

        modis_reflectance_dir="data/chichawa/modis/reflectance/",

        modis_mask_dir="data/chichawa/modis/mask/",

        fusion_dir="data/chichawa/fusion/",

        download_point=(-8.651776667052843, 31.427240424463648),

        download_buffer_km=2.25,

        download_start="2016-01-01",

        download_end="2018-12-31",

        download_max_cloud=90.0,

        period_days=120,

    ),

]





def _build_config(site: dict) -> Config:

    return Config(**site)





def main() -> None:

    parser = argparse.ArgumentParser(description="Reflectance fusion v0 runner.")

    parser.add_argument("--sites", nargs="*", default=None, help="Site ids to process.")

    parser.add_argument("--download", action="store_true", help="Run downloader before processing.")

    args = parser.parse_args()



    selected = set(args.sites or [])

    for site in SITES:

        if selected and site["site_id"] not in selected:

            continue

        print(f"\n{'=' * 60}")

        print(f"Processing reflectance site: {site['site_id']}")

        print(f"{'=' * 60}")

        try:

            run_site(_build_config(site), do_download=args.download)

        except Exception:

            traceback.print_exc()





if __name__ == "__main__":

    main()

