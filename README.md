# Buenos Aires Apartment Price Prediction

Can apartment prices in Buenos Aires be predicted from size and location?
This project builds a supervised machine learning pipeline in Python (pandas and scikit-learn) that cleans real estate listings, trains linear regression, Ridge and Lasso models, and compares them on unseen data.

## Result at a glance

| Model | Train RMSE | Test RMSE |
|---|---|---|
| Baseline (always predict the mean price) | $59,700 | $57,576 |
| Linear Regression | $34,200 | $33,088 |
| Ridge (cross-validated α) | $34,204 | $33,071 |
| **Lasso (cross-validated α)** | $34,203 | **$33,069** |

- The best model cuts test error by about **43%** compared with the mean baseline ($57.6k down to $33.1k).
- A one-feature model (size only) reaches a test R² of 0.47 (RMSE $41.8k). Adding location (latitude, longitude, neighbourhood) lowers RMSE by a further $8.7k.
- Apartment size is the strongest predictor. The next strongest are the neighbourhoods Puerto Madero and Palermo (higher prices) and Balvanera, Boca and Once (lower prices).

![Lasso predicted vs actual prices](images/03_lasso_predicted_vs_actual.png)

## What I found (and what I did not)

- **Regularization barely helped here.** Ridge and Lasso beat plain linear regression by under $20 of test RMSE. With about 59 features and roughly 5,000 training rows, the plain model was not overfitting: test error was actually slightly lower than training error. The extra value of regularization in this project is a check that the simple model is stable, not a large accuracy gain.
- **Lasso kept almost every feature** (it dropped 1 of 59 with the cross-validated penalty), so it did not give a much smaller model in this case.
- **Errors grow with price.** The residual plot fans out and the model under-predicts expensive apartments. A linear model on raw prices is a weak fit at the top of the market.

![Residuals](images/04_lasso_residuals.png)

Ideas for improving it are listed under [Next steps](#next-steps).

## Data

- Five CSV files of Buenos Aires property listings (`buenos-aires-real-estate-1.csv` to `-5.csv`), 43,029 rows in total.
- **Subset used:** apartments in *Capital Federal* priced under $400,000. Listings outside the 10th to 90th percentile of covered surface area were removed as outliers, and rows with missing values were dropped.
- **Final dataset:** 6,247 apartments, split 80/20 into 4,997 training and 1,250 test rows (`random_state=42`).
- **Features:** covered surface area (m²), latitude, longitude, neighbourhood (one-hot encoded).
- **Target:** `price_aprox_usd`.

Place the five CSV files in the project root (next to the notebook) before running it.

## Method

1. **Cleaning** (`wrangle.py`): merge the CSVs, filter to the target market segment, trim outliers by quantile, extract latitude, longitude and neighbourhood from string columns, drop unused columns and missing rows.
2. **Missing data and correlations:** checked with bar charts, a `missingno` matrix and a correlation heatmap.
3. **Baseline:** predict the training mean for every apartment (MAE ≈ $44.5k).
4. **Linear regression on size only**, evaluated with MAE, RMSE and R² on train and test sets.
5. **Full-feature pipelines** (`category_encoders.OneHotEncoder` → `StandardScaler` → model) so encoding and scaling are fitted on training data only, which avoids data leakage.
6. **Regularization:** Ridge and Lasso, tested across a range of penalty strengths, then tuned with `RidgeCV` and `LassoCV`.
7. **Model selection:** compared all four models on identical splits using train RMSE, test RMSE and the generalization gap, then inspected residuals and Lasso coefficients.

![Ridge bias-variance trade-off](images/02_ridge_bias_variance.png)

![Top Lasso features](images/05_top_features.png)

## Project structure

```
.
├── Buenos_Aires_house_price.ipynb   # full analysis, from cleaning to model selection
├── wrangle.py                       # reusable data-cleaning functions
├── requirements.txt
├── images/                          # charts used in this README
└── buenos-aires-real-estate-*.csv   # data files (add these yourself)
```

## How to run

```bash
git clone https://github.com/olument14/buenos-aires-house-price-prediction.git
cd buenos-aires-house-price-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Buenos_Aires_house_price.ipynb
```

## Tools

Python, pandas, NumPy, scikit-learn, category_encoders, Matplotlib, Seaborn, missingno, Jupyter.

## Next steps

- Model the log of price (or use a tree-based model such as gradient boosting) to handle the widening errors at higher prices.
- Add features such as number of rooms or floor, which were dropped here because of heavy missing data.
- Report cross-validated scores on the full dataset instead of a single train/test split.
- Wrap the best pipeline in a small app that predicts a price from size and neighbourhood.

## Author

Clement. Feedback and suggestions are welcome through GitHub issues.
