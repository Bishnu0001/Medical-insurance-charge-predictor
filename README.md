# Medical Insurance Charge Predictor

A Machine Learning project that predicts medical insurance charges using Linear Regression in Python.  
This project performs data preprocessing, train-test splitting, model training, prediction, and evaluation using R² and Adjusted R² scores.

---

## Project Overview

The goal of this project is to predict insurance charges based on features such as:

- Age
- Sex
- BMI
- Number of Children
- Smoking Status

The dataset is preprocessed and trained using the Linear Regression algorithm from Scikit-learn.

---

## Technologies Used

- Python
- Pandas
- Seaborn
- Scikit-learn

---

## Dataset

Dataset used: `insurance.csv`

Features:
- age
- sex
- bmi
- children
- smoker
- region

Target:
- charges

---

## Data Preprocessing

The following preprocessing steps were performed:

- Removed unnecessary column:
  - `region`
- Converted categorical values into numerical values:
  - female → 1
  - male → 0
  - yes → 1
  - no → 0

---

## Model Used

### Linear Regression

The model was trained using:

```python
from sklearn.linear_model import LinearRegression
