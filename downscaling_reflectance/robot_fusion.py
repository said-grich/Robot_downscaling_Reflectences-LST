import os

import numpy as np

import sys

import gc

import rasterio

from rasterio import Affine

from rasterio.crs import CRS

import datetime

from tqdm import tqdm

import logging





try:

    import spams

except ImportError:

    print(" CRITICAL ERROR: 'spams' library not found.")

    print("   Please install it using: pip install spams-bin (or conda install python-spams)")

    sys.exit(1)









log_dir = "logs"

os.makedirs(log_dir, exist_ok=True)

log_filename = os.path.join(log_dir, "fusion_log.txt")



logging.basicConfig(

    level=logging.INFO,

    format="%(asctime)s - %(levelname)s - %(message)s",

    handlers=[

        logging.FileHandler(log_filename, mode='w'),

        logging.StreamHandler()

    ]

)





print = logging.info











def load_data(fusion_dir):

    """
    Load MODIS and Landsat data along with their corresponding dates and clear-sky masks.
    """

    filenames = {

        "dataMD": os.path.join("harmonization", "dataMD.npy"),

        "Ddates": os.path.join("harmonization", "Ddates.npy"),

        "dataLD": "dataLD.npy",

        "Ldates": "Ldates.npy",

        "clrLD": "clrLD.npy",

        "clrMD": "clrMD.npy"

    }



    loaded_data = {}



    for key, relative_path in filenames.items():

        file_path = os.path.join(fusion_dir, relative_path)

        try:

            if key in ["Ddates", "Ldates"]:

                loaded_data[key] = np.load(file_path, allow_pickle=True)

            else:

                loaded_data[key] = np.load(file_path)

            print(f" Successfully loaded {relative_path}")

        except FileNotFoundError:



            if key == "clrMD":

                print(f" Warning: {relative_path} not found. Fusion will proceed without MODIS masking.")

                loaded_data[key] = None

            else:

                print(f" Error: {relative_path} not found in {fusion_dir}.")

                loaded_data[key] = None

        except Exception as e:

            print(f" An error occurred while loading {relative_path}: {e}")

            loaded_data[key] = None



    return loaded_data





def interpolate_landsat(target_date, Ldates_int, dataLD):

    """
    Estimate missing Landsat image by interpolating between closest neighbors.
    """

    if target_date not in Ldates_int:

        before_indices = np.where(Ldates_int < target_date)[0]

        after_indices = np.where(Ldates_int > target_date)[0]



        if len(before_indices) == 0 or len(after_indices) == 0:





            all_diffs = np.abs(Ldates_int - target_date)

            nearest_idx = np.argmin(all_diffs)

            return dataLD[nearest_idx]



        before_idx = np.max(before_indices)

        after_idx = np.min(after_indices)





        d1 = target_date - Ldates_int[before_idx]

        d2 = Ldates_int[after_idx] - target_date

        total_dist = d1 + d2



        w1 = d2 / total_dist

        w2 = d1 / total_dist



        interpolated_image = (dataLD[before_idx] * w1) + (dataLD[after_idx] * w2)

        return interpolated_image.astype(dataLD.dtype)

    else:



        return dataLD[Ldates_int == target_date][0]





def prepare_fusion_inputs(

    target_date,

    Ddates_int,

    dataMD,

    Ldates_int,

    dataLD,

    clrLD,

    clrMD,

    interpolate_func=interpolate_landsat,

    period_days=120

):

    """
    Prepare data for fusion, applying clear-sky masks to training pairs.
    """



    if target_date not in Ddates_int:

        raise ValueError(f"Target date {target_date} not found in MODIS dates.")



    modis_idx = np.where(Ddates_int == target_date)[0][0]

    input_modis_predict = dataMD[modis_idx]





    input_landsat_nearest = interpolate_func(target_date, Ldates_int, dataLD)





    landsat_start = target_date - period_days

    landsat_end = target_date + period_days





    landsat_indices = np.where((Ldates_int >= landsat_start) & (Ldates_int <= landsat_end))[0]





    valid_pairs = []

    for l_idx in landsat_indices:

        l_date = Ldates_int[l_idx]

        if l_date in Ddates_int:

             m_idx = np.where(Ddates_int == l_date)[0][0]



             valid_pairs.append((l_idx, m_idx))



    if not valid_pairs:

        raise ValueError("No common Landsat-MODIS dates found in the specified window.")





    l_indices = [p[0] for p in valid_pairs]

    m_indices = [p[1] for p in valid_pairs]





    input_landsat_series = dataLD[l_indices]

    input_modis_series = dataMD[m_indices]











    mask_landsat = clrLD[l_indices].astype(bool)





    if clrMD is not None:



        if clrMD.shape[0] >= np.max(m_indices):

             mask_modis = clrMD[m_indices].astype(bool)







             valid_mask = mask_landsat & mask_modis

        else:

             print(" Warning: clrMD shape mismatch. Using only Landsat mask.")

             valid_mask = mask_landsat

    else:

        valid_mask = mask_landsat















    valid_mask_expanded = valid_mask[:, np.newaxis, :, :]





    input_landsat_series = input_landsat_series * valid_mask_expanded

    input_modis_series = input_modis_series * valid_mask_expanded







    print(f"Selected {len(valid_pairs)} pairs. Applied masking.")









    return input_landsat_series, input_modis_series, input_modis_predict, input_landsat_nearest





def normC2(X):

    """
    Normalize the input matrix X.
    """

    N_feature, N_num = X.shape

    imMIN = np.mean(np.min(X, axis=0))

    imMAX = np.mean(np.max(X, axis=0))





    range_val = imMAX - imMIN

    if range_val == 0: range_val = 1e-6



    res = (X - imMIN) / (range_val + 1e-6)

    divd = N_feature * 100

    return np.asfortranarray(res / divd, dtype=np.float64), (imMIN, imMAX, divd)





def robot(input_landsat_series, input_modis_series, input_modis_predict, input_landsat_nearest):



    ROBOT_beta = 1

    ROBOT_lambda1 = 3

    bSize = 20

    step = 5

    ROBOT_thresh = [0.95, 1.05]



    num_series, num_band, H, W = input_landsat_series.shape

    R = int(np.ceil((H-bSize)/step)) + 1

    C = int(np.ceil((W-bSize)/step)) + 1



    output_predict = np.zeros_like(input_landsat_nearest, dtype=np.float32)

    cnt = np.zeros([H, W], dtype=np.float32)



    for r in range(R):

        for c in range(C):



            r_start = min(r * step, H - bSize)

            c_start = min(c * step, W - bSize)

            r_end = r_start + bSize

            c_end = c_start + bSize





            pat_dataLD = input_landsat_series[:, :, r_start:r_end, c_start:c_end].astype(np.float32)

            pat_dataMD = input_modis_series[:, :, r_start:r_end, c_start:c_end].astype(np.float32)

            pat_nearL  = input_landsat_nearest[:, r_start:r_end, c_start:c_end].astype(np.float32)

            pat_predM  = input_modis_predict[:, r_start:r_end, c_start:c_end].astype(np.float32)





            colFDo = pat_dataLD.reshape([num_series, -1]).T

            colCDo = pat_dataMD.reshape([num_series, -1]).T

            colCp = pat_predM.reshape([1, -1]).T

            colFr = pat_nearL.reshape([1, -1]).T



            blockH = pat_dataLD.shape[2]

            blockW = pat_dataLD.shape[3]





            colFD, statsF = normC2(colFDo)

            colCD, statsC = normC2(colCDo)



            imMIN, imMAX, divd = statsC

            colCp = np.asfortranarray((colCp - imMIN) / (imMAX - imMIN + 1e-6) / divd, dtype=np.float64)

            imMIN, imMAX, divd = statsF

            colFr = np.asfortranarray((colFr - imMIN) / (imMAX - imMIN + 1e-6) / divd, dtype=np.float64)









            X = np.vstack([colCp, colFr * ROBOT_beta])

            D = np.vstack([colCD, colFD * ROBOT_beta])



            param = {

                "lambda1": ROBOT_lambda1,

                "numThreads": -1,

                "mode": 0,

                "pos": True,

            }





            alpha = spams.lasso(X, D, **param)

            coefRes = np.array(alpha.todense())





            tmpFp = (colFDo @ coefRes).T.reshape([-1, num_band, blockH, blockW])





            sum_coef = np.sum(coefRes, axis=0)

            resMask = ~((ROBOT_thresh[0] < sum_coef) & (sum_coef < ROBOT_thresh[1]))



            if np.sum(resMask) > 0:

                tmpCp = (colCDo @ coefRes).T.reshape([-1, num_band, blockH, blockW])



                tmpFp = tmpFp + (pat_predM - tmpCp)





            output_predict[:, r_start:r_end, c_start:c_end] += np.clip(tmpFp, 0, 10000)[0]

            cnt[r_start:r_end, c_start:c_end] += 1





    output_predict /= (cnt + 1e-6)

    return output_predict





def main_fusion_workflow(

    fusion_dir,

    target_date,

    landsat_meta_path,

    period_days=120,

    ROBOT_beta=1,

    ROBOT_lambda1=3,

    bSize=20,

    step=5,

    ROBOT_thresh=[0.95, 1.05]

):



    data = load_data(fusion_dir)

    dataMD = data.get("dataMD")

    Ddates = data.get("Ddates")

    dataLD = data.get("dataLD")

    Ldates = data.get("Ldates")

    clrLD = data.get("clrLD")

    clrMD = data.get("clrMD")



    if any(item is None for item in [dataMD, Ddates, dataLD, Ldates, clrLD]):

        print(" One or more required data files are missing. Exiting.")

        return



    Ddates_int = np.array(Ddates, dtype=int)

    Ldates_int = np.array(Ldates, dtype=int)





    try:

        inputs = prepare_fusion_inputs(

            target_date=target_date,

            Ddates_int=Ddates_int,

            dataMD=dataMD,

            Ldates_int=Ldates_int,

            dataLD=dataLD,

            clrLD=clrLD,

            clrMD=clrMD,

            interpolate_func=interpolate_landsat,

            period_days=period_days

        )





        input_landsat_series, input_modis_series, input_modis_predict, input_landsat_nearest = inputs



    except ValueError as e:

        print(f" Error in preparing fusion inputs: {e}")

        return





    print(f" Starting ROBOT Fusion for date {target_date}...")

    fused_image = robot(

        input_landsat_series=input_landsat_series,

        input_modis_series=input_modis_series,

        input_modis_predict=input_modis_predict,

        input_landsat_nearest=input_landsat_nearest

    )





    try:

        with rasterio.open(landsat_meta_path) as src:

            meta = src.meta.copy()



        meta.update({

            "driver": "GTiff",

            "height": fused_image.shape[1],

            "width": fused_image.shape[2],

            "count": fused_image.shape[0],

            "dtype": 'float32'

        })



        fused_images_dir = os.path.join(fusion_dir, "fused_images")

        os.makedirs(fused_images_dir, exist_ok=True)

        fused_image_path = os.path.join(fused_images_dir, f"fused_{target_date}.tif")



        with rasterio.open(fused_image_path, 'w', **meta) as dst:

            dst.write(fused_image)

        print(f" Saved fused image: {fused_image_path}")



    except Exception as e:

        print(f" Error exporting GeoTIFF: {e}")













if __name__ == "__main__":



    base_dir = "../data/regional2_SRs"

    fusion_dir = os.path.join(base_dir, "fusion")

    landsat_meta_path = os.path.join(base_dir, "Landsat/Landsat_SR_2024-11-27.tif")





    start_date = datetime.date(2024, 10, 1)

    end_date = datetime.date(2025, 12, 31)



    date_list = [

        start_date + datetime.timedelta(days=x)

        for x in range((end_date - start_date).days + 1)

    ]





    allowed_dates_raw = [

        "20-01-2025"









    ]



    allowed_dates_set = {

        datetime.datetime.strptime(d, "%d-%m-%Y").strftime("%Y-%m-%d")

        for d in allowed_dates_raw

    }





    for current_date in tqdm(date_list, desc="Fusing Images", unit="image"):



        current_date_iso = current_date.strftime("%Y-%m-%d")





        if current_date_iso not in allowed_dates_set:



             continue



        target_date = int(current_date.strftime('%Y%j'))

        print(f"\n Processing: {current_date_iso} (YYYYDDD: {target_date})")



        try:

            main_fusion_workflow(

                fusion_dir=fusion_dir,

                target_date=target_date,

                landsat_meta_path=landsat_meta_path,

                period_days=150,

                ROBOT_beta=1,

                bSize=20,

                step=5

            )

        except KeyboardInterrupt:

            print("\n Process interrupted by user.")

            break

        except Exception as e:

            print(f" Critical failure for date {current_date}: {e}")
