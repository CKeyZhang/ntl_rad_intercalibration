# Radiometric Intercalibration of Multi-Source Nighttime Light Images

This repository implements a radiometric intercalibration framework for high-resolution multi-source nighttime light images using linear regression models. The primary goal of this project is to align different sources of nighttime light data (e.g., from SDGSAT-1 and Yangwang-1) to ensure consistency for further analysis.

## What It Does

### 1. Linear Regression for Radiometric Calibration (`1_linear_regression.py`)

The script `1_linear_regression.py` performs the following tasks:

* **Input**: Two images are required for the calibration process:

  * **Reference Image (A)**: A stable image with consistent nighttime light values.
  * **Target Image (B)**: An image that needs to be radiometrically corrected (e.g., Yangwang-1 and SDGSAT-1).
* **Process**:

  * Background values are handled for both images.
  * A linear regression model is iteratively fitted to the data.
* **Output**: The output is the set of parameters derived from the linear regression model that will be used for the radiometric correction of the target image.

> **Note**: The reference image and the target image should be manually cropped from stable urban areas or islands with consistent nighttime light values to ensure effective calibration.

### 2. Image Restoration (`2_restore_img.py`)

The script `2_restore_img.py` is responsible for applying the parameters obtained from the linear regression process:

* **Input**:

  * The full reference image (A) and the target image (B).
  * The linear regression parameters derived from `1_linear_regression.py`.
* **Process**: The script applies the radiometric correction to the entire target image using the fitted parameters.
* **Output**: The corrected version of image B, denoted as B'.

## Project Structure

The repository contains the following files:

```
1_linear_regression.py        # Linear regression model for radiometric calibration.
2_restore_img.py              # Applies the calibration to the target image.
README.md                    # Project documentation (this file).
```

## Requirements

To run the code, you will need to install the following dependencies:

* Python 3.6+
* `numpy`
* `scikit-learn` (for linear regression)
* `matplotlib` (for visualization, optional)

You can install the required dependencies using `pip`:

```bash
pip install numpy scikit-learn matplotlib
```

## How to Use

1. **Prepare the Input Data**:

   * Select stable urban areas or islands from both the reference image and target image. These will be used for training the linear regression model.

2. **Run `1_linear_regression.py`**:

   * This script takes in the cropped reference and target images, processes the background values, and fits a linear regression model to obtain the calibration parameters.

   ```bash
   python 1_linear_regression.py --reference_image A.png --target_image B.png
   ```

3. **Apply the Calibration**:

   * After obtaining the calibration parameters, you can apply them to the full target image using `2_restore_img.py`.

   ```bash
   python 2_restore_img.py --reference_image A_full.png --target_image B_full.png --calibration_params params.txt
   ```

4. **Results**:

   * The output will be the radiometrically corrected target image (`B'`).

## Notes

* **Model Input**: The choice of reference and target images significantly influences the calibration accuracy. Ensure that stable nighttime light values are used.
* **Image Size**: The images should be of high resolution to ensure precise calibration.
* **Background Processing**: Special care is taken to handle background pixels, which may need specific treatment for accurate calibration.
