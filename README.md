# Week 03 - Supervised Prediction Comparison

## Overview
This project compares supervised learning models for classification and regression.

## Folder structure
- `walkthrough/lesson.py`: reproduces the Sheet 3 hands-on example.
- `walkthrough/prediction_contract.py`: checks the prediction input shape and linear prediction.
- `classification/wine_classification.py`: compares Dummy, Logistic Regression, KNN and SVM on the built-in Wine dataset.
- `regression/synthetic_regression.py`: compares Dummy and Linear Regression, then a Polynomial Regression pipeline on a synthetic numeric dataset.
- `outputs/`: actual console outputs from running the scripts.

## Requirements
Python 3.10+ and the packages in `requirements.txt`.

Install:
```bash
python -m pip install -r requirements.txt
```

## Run
From the `week-03` directory:
```bash
python walkthrough/lesson.py
python walkthrough/prediction_contract.py
python classification/wine_classification.py
python regression/synthetic_regression.py
```

## Data provenance
- Classification uses scikit-learn's built-in Wine recognition dataset (`sklearn.datasets.load_wine`).
- Regression uses a small synthetic numeric dataset created in the script with NumPy and a fixed random seed.

## Method
Each task uses a development/test split. Candidate models are compared with 5-fold cross-validation on the development data. The selected candidate is fitted on all development rows and evaluated once on the held-out test set.

## Target and algorithms
- Classification target: wine class label (category). Models: Dummy Classifier, Logistic Regression, K-Nearest Neighbors and RBF Support Vector Classifier. Macro F1 is used for validation and test evaluation.
- Regression target: a continuous numeric value. Models: Dummy Regressor, Linear Regression and a degree-2 PolynomialFeatures + LinearRegression pipeline. Mean Absolute Error (MAE) is used.

## Limitations
The synthetic regression data is small and generated for learning. Results do not establish performance on a real business dataset. The built-in Wine dataset is a teaching dataset; results should not be generalized to unrelated wine samples without suitable external validation. Cross-validation scores can vary with dataset and split choices.
