# 🚢 Titanic Survival Prediction
### A 4-Part Machine Learning Series — Structured for GitHub & Portfolio

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=flat-square)
![Notebooks](https://img.shields.io/badge/Notebooks-4-brightgreen?style=flat-square)
![Status](https://img.shields.io/badge/NB%2001-Complete-brightgreen?style=flat-square)

---

## Series Overview

| # | Notebook | Algorithm | Status |
|---|----------|-----------|--------|
| 01 | `01_logistic_regression.ipynb` | Logistic Regression | ✅ Complete |
| 02 | `02_decision_tree.ipynb`       | Decision Tree       | 🔧 In Progress |
| 03 | `03_random_forest.ipynb`       | Random Forest       | 🔧 In Progress |
| 04 | `04_adaboost.ipynb`            | AdaBoost            | 🔧 In Progress |

Each notebook is self-contained and follows the same structure:  
**Setup → EDA → Pipeline → CV → Tuning → Evaluation → Save**

---

## Repository Structure

```
titanic-survival-prediction/
│
├── data/
│   └── train.csv                        ← Titanic dataset (891 rows)
│
├── notebooks/
│   ├── 01_logistic_regression.ipynb     ← Complete · 81.9% CV · AUC 0.876
│   ├── 02_decision_tree.ipynb           ← Scaffold ready
│   ├── 03_random_forest.ipynb           ← Scaffold ready
│   └── 04_adaboost.ipynb                ← Scaffold ready
│
├── outputs/
│   ├── figures/                         ← All plots saved here (nb01_lr_*.png)
│   │   ├── nb01_lr_01_missing_and_target.png
│   │   ├── nb01_lr_02_categorical_predictors.png
│   │   ├── nb01_lr_03_numerical_features.png
│   │   ├── nb01_lr_04_cv_fold_scores.png
│   │   ├── nb01_lr_05_gridsearch.png
│   │   ├── nb01_lr_06_cm_roc.png
│   │   └── nb01_lr_07_pr_coefficients.png
│   │
│   └── nb01_results_summary.pkl         ← Baseline results for NB 02–04 comparison
│
├── models/
│   └── nb01_logistic_regression.pkl     ← Trained pipeline (pickle)
│
├── src/
│   └── transformers.py                  ← Shared custom transformers
│
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/yourusername/titanic-survival-prediction.git
cd titanic-survival-prediction

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook notebooks/
```

> **Important:** Download `train.csv` from [Kaggle Titanic](https://www.kaggle.com/c/titanic/data) and place it in the `data/` folder before running.

---

## NB 01 · Logistic Regression — Results

| Metric | Value |
|--------|-------|
| Best CV Accuracy | **81.9%** |
| ROC-AUC | **0.876** |
| Average Precision | **0.831** |
| Best Params | C=1 · L2 · liblinear |
| CV Strategy | Stratified 5-Fold |
| Total Grid Fits | 60 |

### Pipeline Architecture

```
Raw (891 × 11)
     │
     ▼  DropHighCardinality      → removes Name, Ticket, Cabin
     │
     ▼  ColumnTransformer
     │    Numerical : Impute(median) → StandardScaler
     │    Categorical: Impute(mode) → RareLabelEncoder → OHE(drop='first')
     │
     ▼  VarianceThreshold(0.01)  → removes near-constant columns
     │
     ▼  LogisticRegression       → class_weight='balanced'
```

### Key Design Decisions

**Why a Pipeline?**  
All preprocessing fits on the training fold only. No information from the validation fold contaminates the scaler, imputer, or encoder — zero data leakage.

**Why Stratified K-Fold over train/test split?**  
The dataset has a 61/39 class imbalance. Stratification preserves this ratio in every fold, giving a reliable accuracy estimate with lower variance.

**Why Logistic Regression first?**  
It provides an interpretable, regularised baseline. Coefficients directly show feature importance. Future models (DT, RF, AdaBoost) only add value if they meaningfully beat this baseline.

**Why `RareLabelEncoder`?**  
Groups categories appearing in <5% of rows into `'Other'` before OHE, preventing near-zero-variance dummy columns.

---

## Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.3.0
feature-engine>=1.6.0
matplotlib>=3.6.0
seaborn>=0.12.0
jupyter>=1.0.0
```

---

## Naming Convention

| Pattern | Meaning |
|---------|---------|
| `nb01_lr_*.png` | NB 01 · Logistic Regression figures |
| `nb02_dt_*.png` | NB 02 · Decision Tree figures |
| `nb03_rf_*.png` | NB 03 · Random Forest figures |
| `nb04_ab_*.png` | NB 04 · AdaBoost figures |
| `nb0*_results_summary.pkl` | Per-notebook results for final comparison |

---

*Built with scikit-learn · feature-engine · pandas · matplotlib · seaborn*
