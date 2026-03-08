# -*- coding: utf-8 -*-
"""
    Fit the coefficients for SDG and YW using Yin Zimin's method (multiple linear regression)
    
    Created on 2024-7-16
    @author: Joyce
"""

import os, re
import numpy as np
from osgeo import gdal_array, gdal, ogr
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib as mpl
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

from scipy.signal import convolve2d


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

# Function to create a Gaussian filter
def gaussian_filter(size: int, sigma: float):
    center = size // 2
    x = np.arange(0, size, 1, float)
    y = x[:, np.newaxis]
    filter = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma ** 2))  # Gaussian filter formula
    return filter / np.sum(filter)


# Define loss function for optimization
def loss_function(params, x1, x2, x3, y):
    a0, a1, a2, a3, sigma = params
    # Apply Gaussian low-pass filter to the three x bands
    gaussian = gaussian_filter(3, sigma)
    filtered_x1 = convolve2d(x1, gaussian, mode='same', boundary='symm').flatten()
    filtered_x2 = convolve2d(x2, gaussian, mode='same', boundary='symm').flatten()
    filtered_x3 = convolve2d(x3, gaussian, mode='same', boundary='symm').flatten()
    flatten_y = y.flatten()

    # Remove elements corresponding to the no-data value
    x1_f = np.delete(filtered_x1, nodata_indices)    
    x2_f = np.delete(filtered_x2, nodata_indices)    
    x3_f = np.delete(filtered_x3, nodata_indices)   
    y_f = np.delete(flatten_y, nodata_indices)  

    # Predicted output using the linear model
    y_pred = a1 * x1_f + a2 * x2_f + a3 * x3_f + a0
    diff = np.abs(y_pred - y_f)  # Absolute difference between predicted and actual values
    std_diff = np.std(diff)  # Calculate the standard deviation of the difference

    return std_diff

if __name__ == '__main__':

    # 1. Paths and Parameters
    train_YW_path = r"D:\00_intercalibration_exp\1_Antakya\9_2_Yin\2_train_test_data\yw20230211_train.tif"  # Reference image training dataset
    train_SDG_path = r"D:\00_intercalibration_exp\1_Antakya\9_2_Yin\2_train_test_data\SDG20230822_train.tif"  # To-be-calibrated image training dataset
    para_outpath = r"D:\00_intercalibration_exp\1_Antakya\9_2_Yin\3_res\param.csv"  # Output model parameters
    SDG_threshold = 0  # Background threshold
    yw_threshold = 7.92  # Background threshold

    # 2. Read the data
    yw_width, yw_height, yw_geotrans, yw_proj, yw_data, yw_nodata = ReadYWImage(train_YW_path)
    SDG_width, SDG_height, SDG_geotrans, SDG_proj, SDG_data, SDG_nodata, SDG_band = ReadSDGImage(train_SDG_path)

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

    # 4. Linear Regression

    # 4.1 Initialize parameters
    params_initial = np.array([0., 0., 0., 0., 0.1])  # Initial parameters (a0, a1, a2, a3, sigma)
    a0, a1, a2, a3, sigma = params_initial
    nodata_rows, nodata_cols = np.where(yw_data == yw_nodata)  # Find the indices of the no-data values
    nodata_indices = nodata_rows * yw_data.shape[1] + nodata_cols  # Convert indices to a 1D array
    yw_data_copy = np.copy(yw_data)  # Create a deep copy of the YW data
    yw_data_copy[yw_data_copy == yw_nodata] = 0  # Set no-data values to zero
    SDG_data_copy = np.copy(SDG_data)  # Create a deep copy of the SDG data
    SDG_data_copy[SDG_data_copy == SDG_nodata] = 0  # Set no-data values to zero

    # Prepare the data for regression
    x1 = SDG_data_copy[0].astype(np.float32)
    x2 = SDG_data_copy[1].astype(np.float32) 
    x3 = SDG_data_copy[2].astype(np.float32) 
    y = yw_data_copy.astype(np.float32)

    # 4.2 Initial parameter optimization to determine sigma value
    param = minimize(loss_function, params_initial, args=(x1, x2, x3, y))  # Minimize the loss function
    a0, a1, a2, a3, sigma = param.x
    print(param.x)

    # Apply Gaussian filter to the three x bands
    gaussian = gaussian_filter(3, sigma)
    filtered_x1 = convolve2d(x1, gaussian, mode='same', boundary='symm').flatten()
    filtered_x2 = convolve2d(x2, gaussian, mode='same', boundary='symm').flatten()
    filtered_x3 = convolve2d(x3, gaussian, mode='same', boundary='symm').flatten()
    flatten_y = y.flatten()

    # Create an empty DataFrame to store results
    df = pd.DataFrame(columns=['m', 'R2', 'abnormal_pre', 'sigma', 'a0', 'a1', 'a2', 'a3'])

    # 4.3 Iteration to explore possible m values and find the optimal one
    for m in np.arange(1, 5, 0.1):
        print("---------------------------------------")
        print("m=", m)

        # Remove elements corresponding to the no-data values
        x1 = np.delete(filtered_x1, nodata_indices)    
        x2 = np.delete(filtered_x2, nodata_indices)    
        x3 = np.delete(filtered_x3, nodata_indices)   
        y = np.delete(flatten_y, nodata_indices) 

        # Prepare the data for fitting
        x1_f = np.copy(x1)
        x2_f = np.copy(x2)
        x3_f = np.copy(x3)
        y_f = np.copy(y)

        # Initialize coefficients
        a0, a1, a2, a3, sigma = param.x

        std_lst = []  # List to store standard deviation values
        while True:
            y_pred = a1 * x1_f + a2 * x2_f + a3 * x3_f + a0  # Predict the output using the linear model
            diff = np.abs(y_pred - y_f)  # Calculate the difference
            std_diff = np.std(diff)  # Calculate standard deviation of the difference
            std_lst.append(std_diff)

            # Find the indices of abnormal values
            indices = np.where(diff > m * std_diff)   

            if len(std_lst) > 1 and abs(std_lst[-1] - std_lst[-2]) <= 10:
                break  # Stop if the change in standard deviation is small enough
            else:
                # Remove abnormal values and re-fit
                x1_f = np.delete(x1_f, indices)
                x2_f = np.delete(x2_f, indices)
                x3_f = np.delete(x3_f, indices)
                y_f = np.delete(y_f, indices)

                # Perform multivariate linear regression
                X = np.column_stack((x1_f, x2_f, x3_f))  # Stack the input features
                model = LinearRegression().fit(X, y_f)  # Fit the model
                y_pred = model.predict(X)  # Predict the output
                r2 = r2_score(y_f, y_pred)  # Calculate R2 score
                a0 = model.intercept_  # Update intercept
                a1, a2, a3 = model.coef_  # Update coefficients
        
        # Calculate the percentage of abnormal points removed
        abnormal_per = (len(x1) - len(x1_f)) / len(x1)
        print("abnormal percentage: {:.2f}".format(abnormal_per))

        # Calculate R2 for the training set
        print("R2: {:.2f}".format(r2))
        print(std_lst)

        # Prepare the new row of data to add to the DataFrame
        new_row = {
            'm': m,
            'R2': r2,
            'abnormal_pre': abnormal_per,
            'sigma': sigma,
            'a0': a0,
            'a1': a1,
            'a2': a2,
            'a3': a3
        }

        new_row_df = pd.DataFrame([new_row])  # Convert the new row to DataFrame

        # Add the new row to the DataFrame
        df = pd.concat([df, new_row_df], ignore_index=True)

    # Save the results to a CSV file
    df.to_csv(para_outpath, index=False)