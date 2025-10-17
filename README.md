
Name: Sayantika Chakraborty    Roll No.: ME22B190

# Assignment 6 (DA5401): Imputation Strategies for Missing Data

## Overview

This notebook evaluates how different missing value imputation techniques influence downstream logistic regression classification on the UCI Credit Card Default dataset. Four methods are compared: median imputation, linear regression imputation, KNN imputation, and listwise deletion.

## What Is Needed to Run This Notebook

- **Python version:** 3.8 or later
- **Environment:** Jupyter Notebook or Google Colab
- **Required libraries:**
  - pandas
  - numpy
  - scikit-learn
  - os
  - kagglehub (to auto-download dataset, or download manually from UCI ML repo)

Install using pip if needed:

!pip install pandas numpy scikit-learn kagglehub

- **Data:**
  - The notebook will attempt to download the dataset with `kagglehub`.
  - Alternatively, place `UCI_Credit_Card.csv` (or equivalent) in the working directory.

## Models/Experiments in This Notebook

- **Model A:** Simple median imputation for missing values.
- **Model B:** Linear regression imputation for missing `AGE` using other features; median for other features with missing data.
- **Model C:** KNN regression imputation (k=5) for missing `AGE`; median for remaining features.
- **Model D:** Listwise deletion (drop all rows with any missing values).

All models use the same standardized pipeline:
- 80/20 stratified train/test split.
- Feature standardization.
- Logistic regression classifier.
- Results measured by accuracy, precision, recall, and F1-score.

## Final Comparison Table

|                       | Accuracy | Precision | Recall | F1-Score |
|-----------------------|----------|-----------|--------|----------|
| Model A Median        | 0.8075   | 0.6870    | 0.2381 | 0.3537   |
| Model B Linear Reg.   | 0.8073   | 0.6863    | 0.2374 | 0.3527   |
| Model C KNN Imputer   | 0.8077   | 0.6868    | 0.2396 | 0.3553   |
| Model D Listwise Del. | 0.8140   | 0.7537    | 0.2400 | 0.3640   |

## Discussion & Interpretation

- **Listwise deletion** appears to give a marginally higher accuracy and F1-score but at the cost of discarding ~7% of the data. This smaller, cleaner sample is less representative and risks introducing bias.
- The **linear regression imputation** (Model B) is recommended for practical use: it balances accuracy, generalizability, and interpretability, and avoids discarding data.
- **KNN Imputer** gives results comparable to linear regression in this dataset; it can be advantageous if feature relationships are non-linear, but this dataset mainly exhibits linear dependencies.
- **Median imputation** is robust and works as a safe baseline, especially for skewed or outlier-heavy features.

## Usage Instructions (step by step)

1. Ensure the dependencies above are installed in the environment.
2. Download or place the UCI Default of Credit Card Clients dataset in the notebook directory.
3. Run the notebook cells from top to bottom without skipping.
4. Review each markdown block for theoretical explanations and practical justifications.

