import sys

import os

import rasterio

from rasterio.warp import calculate_default_transform, reproject

import numpy as np



HERE = os.path.dirname(os.path.abspath(__file__))

GEFOLKI_PY = os.path.join(HERE, "gefolki", "python")

if GEFOLKI_PY not in sys.path:

    sys.path.insert(0, GEFOLKI_PY)



from algorithm import EFolki

from tools import wrapData

from rasterio.mask import mask

from rasterio.enums import Resampling

from rasterio.warp import calculate_default_transform, reproject

import logging

from datetime import datetime

import re

import multiprocessing

from functools import partial

import numpy as np

from numba import jit, prange



def extract_date_from_filename(file_path):

    """
    Extracts the date (YYYY-MM-DD) from a MODIS filename.

    :param file_path: Full path to the MODIS image.
    :return: Extracted date as a string in 'YYYY-MM-DD' format.
    """

    filename = os.path.basename(file_path)





    match = re.search(r'(\d{4}_\d{2}_\d{2})', filename)

    if match:

        date_str = match.group(1)

        return datetime.strptime(date_str, "%Y_%m_%d").strftime("%Y-%m-%d")

    else:

        raise ValueError(f"Date not found in filename: {filename}")



def resample_image(input_path, reference_path, output_path):

    """Resample an image to match the resolution and extent of a reference image."""

    with rasterio.open(reference_path) as ref_src, rasterio.open(input_path) as src:

        transform, width, height = calculate_default_transform(

            src.crs, ref_src.crs, ref_src.width, ref_src.height, *ref_src.bounds

        )

        kwargs = src.meta.copy()

        kwargs.update({

            'crs': ref_src.crs,

            'transform': transform,

            'width': width,

            'height': height

        })



        with rasterio.open(output_path, 'w', **kwargs) as dst:

            for i in range(1, src.count + 1):

                reproject(

                    source=rasterio.band(src, i),

                    destination=rasterio.band(dst, i),

                    src_transform=src.transform,

                    src_crs=src.crs,

                    dst_transform=transform,

                    dst_crs=ref_src.crs,

                    resampling=Resampling.bilinear

                )



































def resample_image_worker(filename, input_folder, reference_image, output_folder):

    """
    Worker function to resample a single MODIS image.
    """

    if not filename.endswith('.tif'):

        return



    input_path = os.path.join(input_folder, filename)

    output_path = os.path.join(output_folder, filename)





    resample_image(input_path, reference_image, output_path)





def resample_modis_folder(input_folder, reference_image, output_folder):

    """
    Resample all MODIS images in a folder to match the resolution and extent of a reference image using parallel processing.

    :param input_folder: Folder containing the MODIS images.
    :param reference_image: Path to the reference image (e.g., Landsat image).
    :param output_folder: Folder to save the resampled images.
    """

    os.makedirs(output_folder, exist_ok=True)





    filenames = [f for f in os.listdir(input_folder) if f.endswith('.tif')]





    num_cores = multiprocessing.cpu_count()

    pool = multiprocessing.Pool(processes=num_cores)





    worker_func = partial(

        resample_image_worker,

        input_folder=input_folder,

        reference_image=reference_image,

        output_folder=output_folder

    )





    pool.map(worker_func, filenames)





    pool.close()

    pool.join()



    print(f"Resampling completed for {len(filenames)} images.")



def crop_modis_to_landsat(master_image_path, slave_image_folder, output_folder):

    """
    Crop all MODIS images to match the spatial extent of the Landsat image.

    :param master_image_path: Path to the Landsat image.
    :param slave_image_folder: Folder containing MODIS images.
    :param output_folder: Folder to save cropped MODIS images.
    """



    os.makedirs(output_folder, exist_ok=True)





    for slave_filename in os.listdir(slave_image_folder):

        if slave_filename.endswith('.tif'):

            slave_image_path = os.path.join(slave_image_folder, slave_filename)

            output_path = os.path.join(output_folder, slave_filename.replace('.tif', '_cropped.tif'))





            with rasterio.open(slave_image_path) as slave_src:

                slave_image = slave_src.read()

                slave_transform = slave_src.transform

                slave_crs = slave_src.crs





                with rasterio.open(master_image_path) as master_src:

                    master_bounds = master_src.bounds





                    cropped_image, cropped_transform = mask(

                        slave_src,

                        [{

                            "type": "Polygon",

                            "coordinates": [[

                                [master_bounds.left, master_bounds.top],

                                [master_bounds.left, master_bounds.bottom],

                                [master_bounds.right, master_bounds.bottom],

                                [master_bounds.right, master_bounds.top],

                                [master_bounds.left, master_bounds.top]

                            ]]

                        }],

                        crop=True

                    )





                    cropped_metadata = slave_src.meta.copy()

                    cropped_metadata.update({

                        "height": cropped_image.shape[1],

                        "width": cropped_image.shape[2],

                        "transform": cropped_transform

                    })





                    with rasterio.open(output_path, 'w', **cropped_metadata) as dst:

                        dst.write(cropped_image)



def process_image(slave_filename, master_image, master_transform, master_crs, slave_image_folder, output_folder, band_mapping):

    """
    Process a single MODIS image for co-registration.
    """

    if not slave_filename.endswith('.tif'):

        return



    slave_image_path = os.path.join(slave_image_folder, slave_filename)

    output_path = os.path.join(output_folder, slave_filename)





    with rasterio.open(slave_image_path) as slave_src:

        slave_image = slave_src.read()

        slave_transform = slave_src.transform

        slave_crs = slave_src.crs





    coregistered_image = np.zeros((len(band_mapping), slave_image.shape[1], slave_image.shape[2]), dtype=slave_image.dtype)





    for idx, (modis_band, landsat_band) in enumerate(band_mapping.items()):

        u, v = EFolki(master_image[landsat_band], slave_image[modis_band])

        coregistered_image[idx] = wrapData(slave_image[modis_band], u, v)





    with rasterio.open(slave_image_path) as slave_src:

        kwargs = slave_src.meta.copy()

        kwargs.update({

            "height": coregistered_image.shape[1],

            "width": coregistered_image.shape[2],

            "count": len(band_mapping),

        })



        with rasterio.open(output_path, 'w', **kwargs) as dst:

            dst.write(coregistered_image)





def co_register_images(master_image_path, slave_image_folder, output_folder):

    """
    Perform co-registration for MODIS and Landsat images using parallel processing.
    """

    band_mapping = {

    0: 0,



    }

    band_mapping = {

    2: 0,

    3: 1,

    0: 2,

    1: 3,

    5: 4,

    6: 5,

    }





    with rasterio.open(master_image_path) as master_src:

        master_image = master_src.read()

        master_transform = master_src.transform

        master_crs = master_src.crs





    os.makedirs(output_folder, exist_ok=True)





    slave_filenames = [f for f in os.listdir(slave_image_folder) if f.endswith('.tif')]





    num_cores = multiprocessing.cpu_count()

    pool = multiprocessing.Pool(processes=num_cores)





    worker_func = partial(

        process_image,

        master_image=master_image,

        master_transform=master_transform,

        master_crs=master_crs,

        slave_image_folder=slave_image_folder,

        output_folder=output_folder,

        band_mapping=band_mapping

    )





    pool.map(worker_func, slave_filenames)





    pool.close()

    pool.join()



    print(f"Co-registration completed for {len(slave_filenames)} images.")





def scale_modis_image(filename, input_folder, output_folder):

    """
    Worker function to scale a single MODIS image from 0-10000 to 0-1.
    """

    if not filename.endswith('.tif'):

        return



    input_path = os.path.join(input_folder, filename)

    output_path = os.path.join(output_folder, filename.replace(".tif", "_scaled.tif"))





    with rasterio.open(input_path) as src:

        modis_data = src.read().astype(float)

        scaled_data = np.clip(modis_data / 10000, 0, 1)





        meta = src.meta.copy()

        meta.update(dtype="float32")





        with rasterio.open(output_path, "w", **meta) as dst:

            dst.write(scaled_data.astype("float32"))







def scale_modis_to_01_parallel(input_folder, output_folder):

    """
    Scale all MODIS images in a folder from the original range (0-10000) to 0-1 using parallel processing.

    :param input_folder: Folder containing the MODIS images.
    :param output_folder: Folder to save the scaled MODIS images.
    """

    os.makedirs(output_folder, exist_ok=True)





    filenames = [f for f in os.listdir(input_folder) if f.endswith('.tif')]





    num_cores = multiprocessing.cpu_count()

    pool = multiprocessing.Pool(processes=num_cores)





    worker_func = partial(

        scale_modis_image,

        input_folder=input_folder,

        output_folder=output_folder

    )





    pool.map(worker_func, filenames)





    pool.close()

    pool.join()



    print(f"Scaling completed for {len(filenames)} images.")



@jit(nopython=True, cache=True, fastmath=True, parallel=True)

def ROBOT_harmoniz(dataLD, clrLD, dataMD, Ddates=None, dataM=None, Mdates=None,

                   indexL=np.array([0,1,2,3,4,5]), indexM=np.array([0,1,2,3,4,5]),

                   harmoniz_val_thresh=np.array([0.9, 1.1]), harmoniz_decayRatio=0.73,

                   harmoniz_minPatchSize=200, harmoniz_series_minVal=10000, harmoniz_pair_minVal=1000, harmoniz_validRange=np.array([0.8, 1.2])):















    assert len(indexL) == len(indexM)

    Nd, Bf, H, W = dataLD.shape

    Nd, Bc, H, W = dataMD.shape





    valLD = np.zeros_like(clrLD)

    for i in prange(Nd):

        ratios   = np.sum(dataLD[i][indexL] / (dataMD[i][indexM] + 1e-6), axis=0) / Bf

        valLD[i] = clrLD[i] & (harmoniz_val_thresh[0] < ratios) & (ratios < harmoniz_val_thresh[1])





    bSize = max(H, W)

    decayRatio = harmoniz_decayRatio

    numIters = int(np.ceil(np.log(harmoniz_minPatchSize / max(H, W)) / np.log(decayRatio)))

    coefM = np.ones((Bc, H, W), dtype=np.float32)

    for _ in range(numIters):

        R = int(np.ceil((H-bSize)/bSize)) + 1

        C = int(np.ceil((W-bSize)/bSize)) + 1

        for ith in prange(R*C):

            r = ith // C; c = ith % C

            pat_valLD  = valLD [:,    r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize]

            pat_dataLD = dataLD[:, :, r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize]

            pat_dataMD = dataMD[:, :, r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize]

            N_pixels = np.sum(pat_valLD)



            if N_pixels < harmoniz_series_minVal:

                continue

            else:

                for idx in range(len(indexL)):

                    coef = np.linalg.lstsq(pat_dataMD[:, indexM[idx]].ravel()[pat_valLD.ravel()][:, np.newaxis].astype(np.float32),

                                           pat_dataLD[:, indexL[idx]].ravel()[pat_valLD.ravel()].astype(np.float32))[0][0]

                    if harmoniz_validRange[0] < coef < harmoniz_validRange[1]:

                        if dataM is not None:

                            coefM[indexM[idx],r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize] = coefM[indexM[idx],r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize] * coef

                        pat_dataMD[:, indexM[idx]] = pat_dataMD[:, indexM[idx]] * coef

        bSize = int(np.ceil(bSize*decayRatio))







    coefM_Nd = np.ones((Nd, Bc, H, W), dtype=np.float32)

    for idx_img in range(Nd):

        bSize = max(H, W)

        for _ in range(numIters):

            R = int(np.ceil((H-bSize)/bSize)) + 1

            C = int(np.ceil((W-bSize)/bSize)) + 1

            for r in prange(R):

                for c in range(C):

                    pat_valLD  = valLD [idx_img,    r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize]

                    pat_dataLD = dataLD[idx_img, :, r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize]

                    pat_dataMD = dataMD[idx_img, :, r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize]

                    N_pixels = np.sum(pat_valLD)



                    if N_pixels < harmoniz_pair_minVal:

                        continue

                    else:

                        for idx in range(len(indexL)):

                            coef = np.linalg.lstsq(pat_dataMD[indexM[idx]].ravel()[pat_valLD.ravel()][:, np.newaxis].astype(np.float32),

                                                   pat_dataLD[indexL[idx]].ravel()[pat_valLD.ravel()].astype(np.float32))[0][0]

                            if harmoniz_validRange[0] < coef < harmoniz_validRange[1]:

                                if dataM is not None:

                                    coefM_Nd[idx_img, indexM[idx], r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize] = coefM_Nd[idx_img, indexM[idx], r*bSize:r*bSize+bSize, c*bSize:c*bSize+bSize] * coef

                                pat_dataMD[indexM[idx]] = pat_dataMD[indexM[idx]] * coef

            bSize = int(np.ceil(bSize*decayRatio))



    if dataM is not None and dataM.shape[0] > 0:

        N, Bc, H, W = dataM.shape





        for i in prange(N):

            tgtDate = Mdates[i]

            coefM_this = np.ones_like(coefM)



            if tgtDate in Ddates:

                tgtIDX = np.where(Ddates == tgtDate)[0][0]

                coefM_this = coefM * coefM_Nd[tgtIDX]

            else:

                leftDate, rightDate = None, None

                for date in Ddates:

                    if date < tgtDate and (leftDate is None or date > leftDate):

                        leftDate = date

                    if date > tgtDate and (rightDate is None or date < rightDate):

                        rightDate = date



                if leftDate is None and rightDate is None:

                    continue



                if leftDate is None:

                    idxR = np.where(Ddates == rightDate)[0][0]

                    coefM_this = coefM * coefM_Nd[idxR]

                elif rightDate is None:

                    idxL = np.where(Ddates == leftDate)[0][0]

                    coefM_this = coefM * coefM_Nd[idxL]

                else:

                    idxL = np.where(Ddates == leftDate)[0][0]

                    idxR = np.where(Ddates == rightDate)[0][0]





                    dif1 = np.sum(np.power(dataM[i].astype(np.float32) - dataMD[idxL], 2), axis=0) / 10000.0 + 1e-6

                    dif2 = np.sum(np.power(dataM[i].astype(np.float32) - dataMD[idxR], 2), axis=0) / 10000.0 + 1e-6



                    denominator = dif1 + dif2

                    coefM_this = coefM * ((dif2 / denominator) * coefM_Nd[idxL] + (dif1 / denominator) * coefM_Nd[idxR])



            dataM[i] *= coefM_this





        win_size = 2

        kernel_size = 2 * win_size + 1

        kernel = np.full(kernel_size, 1 / kernel_size, dtype=np.float32)



        for ith in prange(H * W):

            idxR = ith // W

            idxC = ith % W

            for idxB in range(Bc):

                dataM[win_size:-win_size, idxB, idxR, idxC] = np.convolve(

                    dataM[:, idxB, idxR, idxC], kernel, mode='same'

                )[win_size:-win_size]

        return dataMD, dataM

















































































































