# CodeAlpha Data Science Internship Projects

> **Internship**: CodeAlpha | **Domain**: Data Science | **Month**: May 2026

A collection of data science projects completed during the CodeAlpha internship program. Each task demonstrates end-to-end machine learning workflows — from exploratory data analysis to model evaluation and business insights.

---

## Table of Contents

- [Overview](#overview)
- [Projects](#projects)
  - [Task 1 – Iris Flower Classification](#task-1--iris-flower-classification)
  - [Task 2 – Sales Prediction](#task-2--sales-prediction)
  - [Task 3 – Unemployment Analysis](#task-3--unemployment-analysis)
  - [Task 4 – Car Price Prediction](#task-4--car-price-prediction)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Author](#author)

---

## Overview

| # | Task | Type | Best Result | Key Tools |
|---|------|------|-------------|-----------|
| 1 | Iris Flower Classification | Classification | 97% Accuracy | Scikit-learn, Seaborn |
| 2 | Sales Prediction | Regression | R² = 0.9887 (Ridge) | XGBoost, SHAP, LightGBM |
| 3 | Unemployment Analysis | EDA / Time-Series | COVID-19 impact insights | Plotly, Seaborn, Pandas |
| 4 | Car Price Prediction | Regression | Dataset preparation | Pandas, Scikit-learn |

---

## Projects

---

### Task 1 – Iris Flower Classification

**Folder**: [`Iris-flowser-classification/`](./Iris-flowser-classification/)

Classify Iris flowers into three species (**Setosa**, **Versicolor**, **Virginica**) using sepal and petal measurements. A classic multi-class classification benchmark.

#### Dataset
- **Source**: [Kaggle – Iris Species](https://www.kaggle.com/datasets/uciml/iris)
- **Samples**: 150 | **Features**: 4 (Sepal Length, Sepal Width, Petal Length, Petal Width)
- **Classes**: 3 (Setosa, Versicolor, Virginica)

#### Models Trained
| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~97% |
| Decision Tree | ~97% |
| **Random Forest** | **~97%** |
| SVM (RBF Kernel) | ~97% |

#### Key Findings
- Petal Length and Petal Width are the most discriminative features
- Setosa is linearly separable from the other two species
- Versicolor and Virginica show slight overlap in feature space

#### Run It
```bash
cd Iris-flowser-classification
pip install -r requirements.txt
jupyter notebook iris_classification.ipynb
```

---

### Task 2 – Sales Prediction

**Folder**: [`sales-prediction/`](./sales-prediction/)

Predict sales revenue from advertising spend across TV, Radio, and Newspaper channels. Enhanced with feature engineering, customer segmentation, SHAP interpretability, and 9 regression models.

#### Dataset
- **Source**: [Kaggle – Advertising Dataset](https://www.kaggle.com/datasets/bumba5341/advertisingcsv)
- **Samples**: 200 | **Features**: 3 original → 39 engineered → 21 selected
- **Target**: Sales (units)

#### Models Compared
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
| MLP Neural Net | 0.6153 | 2.8683 | 3.4845 | 25.37% |

#### Feature Engineering Highlights
- Time features: Month, Quarter, Year with cyclical encoding (sin/cos)
- External factors: GDP Growth, Consumer Confidence, Competitor spend
- Interaction terms: TV×Radio, TV×GDP, TV×Newspaper
- Lag & rolling statistics for time-series awareness

#### Key Insights
- **TV advertising** has the highest elasticity (0.32) — 1% increase → 0.32% sales boost
- **TV + Radio combination** shows strong synergistic effect
- Newspaper advertising has near-zero or negative elasticity
- External economic conditions (GDP, Market Growth) measurably impact sales
- 2 customer segments identified: high-spend (Segment 2, avg sales 17.5) vs low-spend (Segment 1, avg sales 12.3)

#### Run It
```bash
cd sales-prediction
pip install pandas numpy scikit-learn statsmodels xgboost lightgbm matplotlib seaborn shap
python sales_prediction.py
# Figures saved to sales-prediction/figures/
```

#### Output Figures (12 Visualizations)
| File | Description |
|------|-------------|
| `01_enhanced_distributions.png` | Feature distribution histograms |
| `02_enhanced_correlation.png` | Correlation heatmap |
| `03_cluster_optimization.png` | Elbow + Silhouette analysis |
| `04_enhanced_clusters.png` | PCA cluster visualization |
| `05_feature_selection.png` | SelectKBest F-scores |
| `06_enhanced_model_comparison.png` | All models R², MAE, RMSE |
| `07_actual_vs_predicted.png` | Scatter plots (top 5 models) |
| `08_shap_summary.png` | SHAP feature importance |
| `09_shap_dependence.png` | SHAP dependence plot |
| `10_partial_dependence.png` | Partial dependence plots |
| `11_sales_by_segment.png` | Sales distribution by segment |
| `12_feature_importance.png` | XGBoost top 15 features |

---

### Task 3 – Unemployment Analysis

**Folder**: [`unemployement-analysis/`](./unemployement-analysis/)

Comprehensive analysis of India's unemployment data with a focus on the COVID-19 pandemic impact. Includes time-series visualization, state-level comparisons, rural vs. urban analysis, and seasonal patterns.

#### Dataset
- **Source**: [Kaggle – Unemployment in India](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india)
- **Coverage**: Indian states | **Period**: Pre-COVID to November 2020
- **Key Variable**: Estimated Unemployment Rate (%)

#### Analysis Phases
1. **Data Loading & Cleaning** — dual dataset merge, whitespace stripping, datetime parsing
2. **Distribution Analysis** — unemployment rate histogram, KDE, boxplots
3. **Time-Series** — national unemployment trend with COVID annotation
4. **COVID Impact** — spike analysis (April–May 2020), phase comparison
5. **Heatmap** — state × time unemployment severity matrix
6. **COVID Phases** — pre/during/recovery boxplot comparisons
7. **Recovery Timeline** — post-peak trajectory by state
8. **Rural vs Urban** — monthly and proportional breakdowns
9. **Seasonal Patterns** — monthly boxplots to detect seasonality
10. **State Rankings** — bar charts, radar charts, regional comparisons
11. **Summary Dashboard** — unified 4-panel summary figure

#### Key Findings
- National unemployment spiked to **23.5%+** during April 2020 lockdown (from ~7-8% baseline)
- **Urban areas** were more severely impacted than rural areas during peak lockdown
- States with tourism/manufacturing dependency showed steeper COVID impact
- Recovery was uneven — some states returned to near-baseline by November 2020, others lagged
- Seasonal patterns exist in Indian unemployment independent of COVID

#### Run It
```bash
cd unemployement-analysis
pip install pandas numpy matplotlib seaborn plotly
python run_analysis.py
# or open: jupyter notebook unemployment_analysis.ipynb
# Figures saved to unemployement-analysis/figures/
```

#### Output Figures (13 Visualizations)
| File | Description |
|------|-------------|
| `fig1_distribution_unemployment.png` | Unemployment rate distribution |
| `fig2_timeseries_national.png` | National trend with COVID marker |
| `fig3_covid_spike_bars.png` | COVID-era unemployment spike |
| `fig4_heatmap_severity.png` | State × time heatmap |
| `fig5_box_covid_phases.png` | Pre/during/recovery boxplots |
| `fig6_recovery_timeline.png` | State-level recovery trajectories |
| `fig7_rural_urban_monthly.png` | Rural vs urban monthly comparison |
| `fig8_rural_urban_proportion.png` | Rural/urban share over time |
| `fig9_seasonal_monthly_boxplot.png` | Seasonality analysis |
| `fig10_radar_state_comparison.png` | Radar chart (top states) |
| `fig11_state_ranking.html` | Interactive Plotly state ranking |
| `fig12_regional_comparison.png` | North/South/East/West comparison |
| `fig13_summary_dashboard.png` | 4-panel summary dashboard |

---

### Task 4 – Car Price Prediction

**Folder**: [`car-price-prediction/`](./car-price-prediction/)

Predict used car prices based on features such as make, model, year, fuel type, transmission, and mileage. Dataset preparation task.

#### Dataset
- **Source**: [Kaggle – Car Price Prediction](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars)
- **File**: `car data.csv`
- **Features**: Car Name, Year, Selling Price, Present Price, Kms Driven, Fuel Type, Seller Type, Transmission, Owner

#### Planned Approach
- Label encoding for categorical variables (Fuel Type, Seller Type, Transmission)
- Feature engineering: Car Age = current year − manufacture year
- Regression models: Linear Regression, Random Forest, XGBoost
- Evaluation: R², MAE, RMSE

---

## Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.8+ |
| **Data Manipulation** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn, XGBoost, LightGBM |
| **Deep Learning** | Scikit-learn MLPRegressor |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Interpretability** | SHAP |
| **Notebooks** | Jupyter Notebook |
| **Statistics** | Statsmodels |

---

## Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Clone the Repository
```bash
git clone https://github.com/Ayyankhan101/codealpha_tasks.git
cd codealpha_tasks
```

### Run Individual Tasks
Navigate to any task folder and follow its README or the instructions in the [Projects](#projects) section above.

```bash
# Example — Task 1
cd Iris-flowser-classification
pip install -r requirements.txt
jupyter notebook iris_classification.ipynb
```

---

## Author

**Ayyan Khan**
- GitHub: [@Ayyankhan101](https://github.com/Ayyankhan101)
- Email: ayynkhan101@gmail.com
- Internship: CodeAlpha — Data Science Track, May 2026

---

*This repository is part of the CodeAlpha internship program. Projects are for educational and portfolio purposes.*
