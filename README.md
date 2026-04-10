# Melbourne Rainfall Prediction

Binary classification project predicting daily rainfall in the Melbourne area using scikit-learn pipelines, grid search cross-validation, and two model architectures.

## Overview

Given historical Australian weather observations (2008–2017), this project builds a model to answer: **will it rain today in Melbourne?**

A key design choice is reframing the original dataset's target. The raw data frames the problem as "predict tomorrow's rain," but several features (e.g., total daily rainfall, evaporation) require the full day to measure — creating data leakage. Instead, the model predicts **today's rain using yesterday's weather data**, which is both leakage-free and more practically deployable.

## Results

| Model | Test Accuracy |
|---|---|
| Random Forest | ~84% |
| Logistic Regression | ~82% |
| Naive baseline (always predict "Yes") | ~76% |

Both models meaningfully outperform the baseline. The dataset is class-imbalanced (~76% rainy days), so precision, recall, and F1-score are also reported per class.

## What's in the Notebook

1. **Data loading & inspection** — Australian Bureau of Meteorology weather data via Kaggle
2. **Data cleaning** — dropping rows with missing values, column renaming for leakage fix
3. **Geographic scoping** — filtering to Greater Melbourne (Melbourne, MelbourneAirport, Watsonia)
4. **Feature engineering** — extracting a `Season` variable from the date column
5. **EDA** — class balance analysis, baseline accuracy
6. **Preprocessing pipeline** — auto-detected numeric (StandardScaler) and categorical (OneHotEncoder) transformers via `ColumnTransformer`
7. **Random Forest** — `GridSearchCV` with `StratifiedKFold`, evaluation, feature importances
8. **Logistic Regression** — same pipeline, different hyperparameter grid, comparison
9. **Model comparison & conclusions**

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/melbourne-rain-prediction.git
cd melbourne-rain-prediction
pip install -r requirements.txt
jupyter notebook australia_rain_prediction.ipynb
```

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn, scikit-learn

See `requirements.txt` for pinned versions.

## Data Source

[Australian Weather Dataset — Bureau of Meteorology via Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)

The notebook fetches the data directly from a public URL — no manual download needed.
