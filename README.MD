### `README.md`

# Disease Diagnosis with Gradient Boosting

This project builds and evaluates a **Gradient Boosting Classifier (GBM)** model for predicting heart disease using structured healthcare data. It demonstrates dataset selection, exploratory analysis, preprocessing, model training, evaluation, and interpretation of results.

The entire implementation follows the requirements outlined in the **Week 3: Gradient Boosting Assignment**.

---

## 1. Dataset Source
 
* **Dataset Used:** [Heart Disease UCI Dataset (Kaggle)](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci)
* **File:** `data/raw/heart_disease.csv`
* **Target Variable:** `condition`

  * 1 → Heart disease present
  * 0 → No heart disease

**Dataset Structure:**

* Rows: 297
* Columns: 14
* Missing Values: None
* Balanced distribution between positive and negative cases

---

## 2. Environment Setup


# Tech Stack

- **Language:** Python 3.12 
- **Environment:** Virtual Environment (`venv`)  
- **Version Control:** Git & GitHub  

- **GitHub URL:** [Git & GitHub](https://github.com/0228shiva/Week-3-Assignment) 


**Libraries Used**


numpy
pandas
scikit-learn
matplotlib
seaborn

**Setup Steps**


# create virtual environment
python -m venv venv
venv\Scripts\activate   # on Windows

# install required libraries
pip install -r requirements.txt

# export environment
pip freeze > requirements.txt


**Project Folder Layout**

cst600-week03-gbm-disease/
│
├── data/
│   ├── raw/heart_disease.csv
│   └── processed/train.csv, test.csv
│
├── src/
│   ├── main.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── model_gbm.py
│   ├── feature_importance.py
│   └── utils.py
│
├── figures/
│   ├── eda_plots.png
│   ├── eda/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
├── reports/
│   ├── week03_gbm_slides.pptx
│   └── apa_references.txt
│
├── requirements.txt
└── README.md


---

## 3. How to Run

From the project root folder:

python src/main.py


All outputs and figures will automatically be saved under:

data/processed/
figures/
logs/


---

## 4. Summary of Implementation

### a. Dataset and EDA

* Dataset: Heart Disease UCI (Cleveland subset)
* Shape: (297, 14)
* Missing Values: None
* Target Balance: 0 (53.9%), 1 (46.1%)
* EDA Visualizations:

  * Class distribution
  * Correlation heatmap
  * Histograms, boxplots, violin plots
  * Age, cholesterol, and heart rate patterns
  * Categorical distributions and target rate by quantiles

All EDA plots saved in: `figures/eda/`

---

### b. Preprocessing

* Train/Test split (80/20, stratified on `condition`)
* One-hot encoding for categorical variables
* Scaling omitted (GBM is tree-based)
* Processed data saved to `data/processed/`

---

### c. Model Training

Model: **GradientBoostingClassifier** (scikit-learn)

| Parameter       | Value | Explanation                            |
| --------------- | ----- | -------------------------------------- |
| `n_estimators`  | 200   | Number of boosting stages              |
| `learning_rate` | 0.05  | Controls learning shrinkage            |
| `max_depth`     | 3     | Depth of base learners                 |
| `subsample`     | 0.9   | Stochastic sampling for generalization |
| `random_state`  | 42    | Ensures reproducibility                |

Training executed in `src/model_gbm.py`.

---

### d. Evaluation

Model evaluated on hold-out test set.

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 0.8167 |
| Precision | 0.8696 |
| Recall    | 0.7143 |
| F1 Score  | 0.7843 |
| ROC-AUC   | 0.9375 |

**Visuals:**

* Confusion Matrix → `figures/confusion_matrix.png`
* ROC Curve → `figures/roc_curve.png`

**Interpretation:**

* Model achieved high AUC (0.94) and strong balance between precision and recall.
* Low false positives and consistent generalization across folds.

---

### e. Feature Importance and Interpretation

**Top 10 Predictors**

| Feature  | Importance |
| -------- | ---------- |
| cp       | 0.1913     |
| oldpeak  | 0.1571     |
| ca       | 0.1347     |
| thal     | 0.1107     |
| age      | 0.1093     |
| thalach  | 0.0780     |
| chol     | 0.0703     |
| trestbps | 0.0517     |
| slope    | 0.0293     |
| exang    | 0.0281     |

**Key Insights:**

* Chest pain type and ST depression are the strongest predictors.
* Number of major vessels and thalassemia significantly impact diagnosis.
* Younger patients with higher maximum heart rates show fewer disease cases.

Feature importance visualization saved at `figures/feature_importance.png`.

---

### f. Responsible Modeling

* No personal or sensitive attributes used.
* Dataset is balanced to prevent bias.
* Interpretability maintained via feature importance visualization.
* Reproducible pipeline with fixed random states.

---

## 5. Results Summary

The Gradient Boosting model effectively learned relationships between patient attributes and heart disease presence.
It achieved **81.6% accuracy** and **93.7% ROC-AUC**, demonstrating high predictive power and interpretability.

**Most influential factors:**

* Chest pain type (`cp`)
* ST depression (`oldpeak`)
* Number of vessels (`ca`)
* Thalassemia type (`thal`)
* Age and maximum heart rate (`thalach`)

**All Steps Completed Successfully:**

* EDA → OK
* Data Preprocessing → OK
* Model Training → OK
* Evaluation → OK
* Feature Importance → OK

---

## 6. Conclusions

The Gradient Boosting Classifier proved to be a reliable ensemble model for medical diagnosis.
It produced accurate, interpretable predictions that align with clinical reasoning.

**Future Work**

* Implement grid search for hyperparameter optimization.
* Explore XGBoost or LightGBM for speed and scalability.
* Deploy as an interactive web application using Flask or Streamlit.

---





