# Sales Prediction Project (Enhanced Version)

Predict future sales based on advertising spend (TV, Radio, Newspaper) using advanced regression models, customer segmentation, and model interpretability.

## Overview

- **Dataset**: 200 observations with advertising spend across TV, Radio, and Newspaper channels
- **Target**: Sales (units)
- **Task**: Predict sales and provide actionable business insights
- **Enhanced**: Time features, external data, advanced models, SHAP interpretability

## Features (Enhanced)

### Data Enhancements
- **Time Component**: Month, Quarter, Year with cyclical encoding (sin/cos)
- **External Data**: GDP Growth, Consumer Confidence, Competitor spend, Market Growth, Holiday Season
- **Lag Features**: Rolling means for TV, Radio, Newspaper, TV rolling std
- **Advanced Segmentation**: K-Means + Hierarchical with Silhouette optimization (k=2)
- **39 total features** after engineering → **21 selected** via SelectKBest + RFE

### Model Improvements
- **9 Models**: OLS, Ridge, Lasso, ElasticNet, Random Forest, XGBoost, LightGBM, MLP, Stacking Ensemble
- **Hyperparameter Tuning**: GridSearchCV for RF, XGBoost
- **Feature Selection**: SelectKBest + RFE (Recursive Feature Elimination)
- **Regularization**: Ridge, Lasso, ElasticNet comparison

### Evaluation Enhancements
- **SHAP Values**: Model interpretability and feature importance
- **Partial Dependence Plots**: Individual feature effects
- **TimeSeriesSplit CV**: Temporal cross-validation for time-aware evaluation

## Installation

```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install pandas numpy scikit-learn statsmodels xgboost lightgbm matplotlib seaborn shap
```

## Usage

```bash
python sales_prediction.py
```

All visualizations saved to `figures/` directory and displayed inline.

## Results (Enhanced)

| Model | R² | MAE | RMSE | MAPE |
|-------|-----|-----|------|------|
| **Ridge** | **0.9887** | **0.4905** | **0.5970** | **4.71%** |
| OLS | 0.9879 | 0.5023 | 0.6169 | 4.54% |
| Random Forest | 0.9876 | 0.4986 | 0.6266 | 5.02% |
| XGBoost | 0.9835 | 0.6057 | 0.7217 | 5.90% |
| Stacking Ensemble | 0.9833 | 0.5890 | 0.7266 | 6.10% |
| LightGBM | 0.9742 | 0.7442 | 0.9022 | 6.14% |
| ElasticNet | 0.9758 | 0.6302 | 0.8740 | 12.30% |
| Lasso | 0.9740 | 0.6625 | 0.9064 | 12.65% |
| MLP | 0.6153 | 2.8683 | 3.4845 | 25.37% |

**Best Model**: Ridge Regression (R²: 98.87%, MAPE: 4.71%)

### TimeSeriesSplit Cross-Validation
- XGBoost: 0.9745 (+/- 0.0283)
- Random Forest: 0.9732 (+/- 0.0315)
- LightGBM: 0.7345 (+/- 0.8193)

## Key Findings (Enhanced)

### Feature Engineering
- **21 selected features** from 34 total (via SelectKBest + RFE)
- **Top Features**: TV_rolling_std, Radio, Newspaper, TV_GDP, Competitor_Radio, TV_Newspaper, Competitor_TV, TV, Total_Ad

### Customer Segments
| Segment | Count | Avg TV | Avg Radio | Avg Newspaper | Avg Sales |
|---------|-------|--------|-----------|---------------|-----------|
| Segment_1 | 134 | 138.02 | 16.61 | 19.11 | 12.31 |
| Segment_2 | 66 | 165.37 | 36.77 | 53.78 | 17.50 |

### Elasticities
- TV: 0.320 (1% increase → 0.32% sales increase)
- Total Ad: 0.336
- Radio: -0.005 (near zero)
- Newspaper: -0.009 (near zero)

### SHAP Insights
- TV advertising has highest positive impact on sales
- GDP Growth and Market Growth are significant external factors
- TV×Radio interaction shows strong positive synergy
- Competitor spend has measurable impact

## Business Recommendations

1. **Use Ridge regression** for production (best R²/MAPE balance, stable)
2. **Prioritize TV advertising** - highest elasticity (0.32)
3. **Combine TV + Radio** - interaction effect significant
4. **Monitor GDP/Market conditions** - external factors impact sales
5. **Use SHAP for stakeholder explainability** - understand model decisions
6. **Avoid over-investing in Newspaper** - near-zero or negative elasticity

## Output Files (Enhanced)

```
figures/
├── 01_enhanced_distributions.png      # All feature distributions
├── 02_enhanced_correlation.png        # Enhanced correlation matrix
├── 03_cluster_optimization.png        # Elbow + Silhouette plots
├── 04_enhanced_clusters.png           # PCA cluster visualization
├── 05_feature_selection.png           # SelectKBest F-scores
├── 06_enhanced_model_comparison.png   # All models comparison
├── 07_actual_vs_predicted.png         # Top models scatter
├── 08_shap_summary.png                # SHAP feature importance
├── 09_shap_dependence.png             # SHAP dependence plots
├── 10_partial_dependence.png          # Partial dependence plots
├── 11_sales_by_segment.png            # Segment analysis
└── 12_feature_importance.png          # XGBoost top features
```

## Project Structure

```
sales-prediction/
├── README.md                  # This file
├── sales_prediction.py        # Main script (enhanced)
├── Advertising.csv           # Original dataset
├── venv/                     # Virtual environment
└── figures/                  # 12 visualization outputs
```

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn, statsmodels
- xgboost, lightgbm, matplotlib, seaborn, shap

## License

MIT