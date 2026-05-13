# Car Price Prediction

Predict used car selling prices based on vehicle features such as make, age, fuel type, transmission, and mileage.

## Dataset

**Source**: [Kaggle – Car Price Prediction (Used Cars)](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars)

| Column | Description |
|--------|-------------|
| Car_Name | Make and model of the car |
| Year | Year of manufacture |
| Selling_Price | Price at which owner wants to sell (target) |
| Present_Price | Current showroom price |
| Kms_Driven | Total distance driven |
| Fuel_Type | Petrol / Diesel / CNG |
| Seller_Type | Dealer / Individual |
| Transmission | Manual / Automatic |
| Owner | Number of previous owners |

## Planned Approach

### Feature Engineering
- `Car_Age` = Current Year − Manufacture Year
- Label encoding for categorical columns (Fuel_Type, Seller_Type, Transmission)
- Drop `Car_Name` or extract brand as a feature

### Models
1. Linear Regression (baseline)
2. Random Forest Regressor
3. XGBoost Regressor

### Evaluation Metrics
- R² (coefficient of determination)
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)

## Requirements

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

## Project Structure

```
car-price-prediction/
├── car data.csv        # Dataset (extracted from archive.zip)
├── archive.zip         # Original download
└── README.md           # This file
```
