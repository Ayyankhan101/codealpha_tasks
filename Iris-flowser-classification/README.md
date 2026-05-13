# Iris Flower Classification

A machine learning project to classify Iris flowers into three species (Setosa, Versicolor, Virginica) based on their sepal and petal measurements.

## Project Overview

This notebook demonstrates:
- Loading and exploring the Iris dataset
- Exploratory Data Analysis (EDA) with visualizations
- Data preprocessing (train/test split, feature scaling)
- Training multiple classification models
- Evaluating model performance
- Making predictions on new data

## Dataset

The Iris dataset contains 150 samples with 4 features:
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

Target: Species (Iris-setosa, Iris-versicolor, Iris-virginica)

## Models Used

1. **Logistic Regression** - Linear baseline classifier
2. **Decision Tree** - Rule-based classifier
3. **Random Forest** - Ensemble of decision trees
4. **Support Vector Machine (SVM)** - RBF kernel

## Requirements

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

## Installation

### Option 1: Using Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: System-wide Installation

```bash
pip install --break-system-packages -r requirements.txt
```

## Usage

1. Launch Jupyter Notebook:
```bash
jupyter notebook iris_classification.ipynb
```

2. Open `iris_classification.ipynb` in your browser

3. Run cells sequentially (Shift + Enter)

## Results

All models achieve **90%+ accuracy** on the test set:
- Logistic Regression: ~97%
- Decision Tree: ~97%
- Random Forest: ~97%
- SVM: ~97%

### Key Insights

1. **Petal Length** and **Petal Width** are the most important features for classification
2. **Setosa** species is linearly separable from the other two
3. **Versicolor** and **Virginica** have some overlap, making them harder to distinguish

## Project Structure

```
Iris-flower-classification/
├── archive.zip           # Original dataset
├── Iris.csv              # Iris dataset
├── requirements.txt      # Python dependencies
├── iris_classification.ipynb  # Main notebook
└── README.md             # This file
```

## Learning Outcomes

- Understanding classification algorithms
- Data preprocessing and feature scaling
- Model evaluation metrics (accuracy, confusion matrix, classification report)
- Cross-validation for robust performance estimation
- Feature importance analysis

## License

This project is for educational purposes.