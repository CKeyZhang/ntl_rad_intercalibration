# -*- coding: utf-8 -*-
"""
    Restore the image after fitting SDG and YW coefficients using Yin Zimin's method
    
    Created on 2024-7-17
    @author: Joyce
"""

import os, re
import numpy as np
from osgeo import gdal_array, gdal, ogr
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib as mpl
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from scipy.signal import convolve2d


# Function to create a Gaussian filter
def gaussian_filter(size: int, sigma: float):
    center = size // 2
    x = np.arange(0, size, 1, float)
    y = x[:, np.newaxis]
    filter = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma ** 2))  # Gaussian filter formula
    return filter / np.sum(filter)

# Function to read YW image data
def ReadYWImage(path):
    dataset = gdal.Open(path)
    im_width = dataset.RasterXSize  # Number of columns in the raster matrix
    im_height = dataset.RasterYSize  # Number of rows in the raster matrix
    im_geotrans = dataset.GetGeoTransform()  # Affine matrix
    im_proj = dataset.GetProjection()  # Map projection information
    im_data = dataset.ReadAsArray(0, 0, im_width, im_height)  # Convert data to array corresponding to the raster matrix
    nodata = dataset.GetRasterBand(1).GetNoDataValue()  # No data value
    del dataset

    return [im_width, im_height, im_geotrans, im_proj, im_data, nodata]

# Function to read SDG image data
def ReadSDGImage(path: str):
    dataset = gdal.Open(path)
    im_width = dataset.RasterXSize  # Number of columns in the raster matrix
    im_height = dataset.RasterYSize  # Number of rows in the raster matrix
    im_geotrans = dataset.GetGeoTransform()  # Affine matrix
    im_proj = dataset.GetProjection()  # Map projection information
    im_data = dataset.ReadAsArray(0, 0, im_width, im_height)  # Convert data to array corresponding to the raster matrix        
    im_bands = dataset.RasterCount  # Number of bands in the image
    nodata = dataset.GetRasterBand(1).GetNoDataValue()  # No data value
    del dataset

    return [im_width, im_height, im_geotrans, im_proj, im_data, nodata, im_bands]

# Function to write an image to disk
def WriteImage(path, width, height, datatype, geotrans, proj, data, nodata):
    # Create output file
    driver = gdal.GetDriverByName("GTiff")  # Data type must be specified for memory space calculation
    dataset = driver.Create(path, width, height, 1, datatype)
    dataset.SetGeoTransform(geotrans)  # Write affine transformation parameters
    dataset.SetProjection(proj)  # Write projection
    dataset.GetRasterBand(1).WriteArray(data)  # Write array data
    dataset.GetRasterBand(1).SetNoDataValue(nodata)  # Set the no-data value
    dataset.FlushCache()  # Flush the cache to ensure data is written to disk
    del dataset

if __name__ == '__main__':
    # 1. Paths and Parameters
    SDG_path = r"D:\00_intercalibration_exp\1_Antakya\9_2_Yin\3_res\1_raw_data\SDG20220822_resample_clip.tif"  # Complete SDGSAT-1 image
    yw_path = r"D:\00_intercalibration_exp\1_Antakya\9_2_Yin\3_res\1_raw_data\yw20230211_clip.tif"  # YW test data
    out_path = r"D:\00_intercalibration_exp\1_Antakya\9_2_Yin\3_res\2_res\SDGSAT_Yin_simulated.tif"  # Output calibrated SDGSAT-1 image

    sigma = 0.1  # Standard deviation for the Gaussian filter
    a0 = 116.901528  # Intercept for linear model
    a1 = 0.759337856  # Coefficient for first band
    a2 = 0.896306291  # Coefficient for second band
    a3 = 1.007625784  # Coefficient for third band

    SDG_threshold = 0  # Background threshold for SDG
    yw_threshold = 7.92  # Background threshold for YW

    # 2. Read the data
    yw_width, yw_height, yw_geotrans, yw_proj, yw_data, yw_nodata = ReadYWImage(yw_path)
    SDG_width, SDG_height, SDG_geotrans, SDG_proj, SDG_data, SDG_nodata, SDG_band = ReadSDGImage(SDG_path)

    # 3. Simple preprocessing for YW and SDG data
    for row in range(yw_height):
        for col in range(yw_width):
            if yw_data[row][col] != yw_nodata and yw_data[row][col] <= yw_threshold:
                yw_data[row][col] = 0  # Set values below the threshold to zero
    
    for i in range(SDG_band):
        for row in range(SDG_height):
            for col in range(SDG_width):   
                if SDG_data[i][row][col] != SDG_nodata and SDG_data[i][row][col] <= SDG_threshold: 
                    SDG_data[i][row][col] = 0  # Set values below the threshold to zero

    # 4. Apply Gaussian filter
    # Set no-data values in YW and SDG data to 0
    nodata_rows, nodata_cols = np.where(yw_data == yw_nodata)  # Find the indices of no-data values
    nodata_indices = nodata_rows * yw_data.shape[1] + nodata_cols  # Convert indices to a 1D array
    yw_data_copy = np.copy(yw_data)  # Create a deep copy of the YW data
    yw_data_copy[yw_data_copy == yw_nodata] = 0  # Set no-data values to zero
    SDG_data_copy = np.copy(SDG_data)  # Create a deep copy of the SDG data
    SDG_data_copy[SDG_data_copy == SDG_nodata] = 0  # Set no-data values to zero
    x1 = SDG_data_copy[0].astype(np.float32)
    x2 = SDG_data_copy[1].astype(np.float32) 
    x3 = SDG_data_copy[2].astype(np.float32) 
    y = yw_data_copy.astype(np.float32)

    # Apply Gaussian low-pass filter to the three bands
    gaussian = gaussian_filter(3, sigma)
    filtered_x1 = convolve2d(x1, gaussian, mode='same', boundary='symm').flatten()
    filtered_x2 = convolve2d(x2, gaussian, mode='same', boundary='symm').flatten()
    filtered_x3 = convolve2d(x3, gaussian, mode='same', boundary='symm').flatten()
    flatten_y = y.flatten()

    # 5. Multivariate linear regression
    # Calculate predicted values using the linear model
    y_pred = a1 * filtered_x1 + a2 * filtered_x2 + a3 * filtered_x3 + a0
    y_pred[nodata_indices] = yw_nodata  # Set no-data indices to the no-data value

    y_pred = y_pred.reshape(yw_data.shape)  # Reshape predicted data back to the original image shape

    # 6. Write the output image
    datatype = gdal.GDT_Float32  # Data type for the output image
    WriteImage(out_path, yw_width, yw_height, datatype, yw_geotrans, yw_proj, y_pred, yw_nodata)  # Write the image to disk