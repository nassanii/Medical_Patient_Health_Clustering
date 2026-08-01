# Medical Patient Health Clustering (K-Means)

An unsupervised Machine Learning project designed to segment cardiovascular and health survey patient data into distinct clinical risk profiles using **K-Means Clustering**.

---

## 📌 Project Overview

This project analyzes patient medical metrics (age, BMI, blood pressure, cholesterol, and glucose levels) to uncover patient risk clusters. By segmenting patients into distinct health profiles, healthcare providers can deliver targeted treatment plans and early interventions.

Key medical features evaluated:
- **`age_years`**: Patient age in years.
- **`bmi`**: Body Mass Index ($\text{kg/m}^2$).
- **`ap_hi`**: Systolic blood pressure (mmHg).
- **`ap_lo`**: Diastolic blood pressure (mmHg).
- **`cholesterol`**: Cholesterol level (1: normal, 2: above normal, 3: well above normal).
- **`gluc`**: Glucose level (1: normal, 2: above normal, 3: well above normal).

---

## 📊 Model Performance & Clustering Validation

Unsupervised clustering algorithms are evaluated using validation metrics rather than standard supervised classification accuracy. The performance of the K-Means algorithm across candidate cluster counts ($K \in [2, 7]$) was measured using **Silhouette Score**, **Davies-Bouldin Index**, and **Within-Cluster Sum of Squares (WCSS / Inertia)**.

### 1. Cluster Evaluation Metrics Across $K$

| Number of Clusters ($K$) | K-Means Silhouette Score | Evaluation Summary |
|---|---|---|
| **$K = 2$** | **0.2878** | High cohesion, but coarse clinical granularity |
| **$K = 3$ (Selected)** | **0.2821** | **Optimal balance** between clinical interpretability and separation |
| **$K = 4$** | 0.2043 | Cluster fragmentation |
| **$K = 5$** | 0.2146 | Increased intra-cluster overlap |
| **$K = 6$** | 0.2205 | Diminishing cluster separation |
| **$K = 7$** | 0.2147 | Sub-cluster redundancy |

### 2. Final Selected Model Metrics ($K = 3$)

- **Final Silhouette Score**: `0.2821`
- **Davies-Bouldin Index**: `1.4557` *(Lower is better; indicates distinct separation between cluster centroids)*

---

## 🩺 Patient Health Cluster Profiles

The model identified 3 distinct clinical risk profiles across 68,693 patient records:

| Feature | Cluster 0: Hypertension & Obesity Hazard | Cluster 1: Healthy / Low Risk | Cluster 2: High Metabolic Risk |
|---|---|---|---|
| **Patient Count** | 21,053 (30.6%) | 40,560 (59.0%) | 7,080 (10.3%) |
| **Mean Age (Years)** | 56.20 | 52.57 | 56.28 |
| **Mean BMI ($\text{kg/m}^2$)** | **30.22** *(Obese)* | **25.74** *(Normal/Slightly Overweight)* | **29.00** *(Overweight)* |
| **Mean Systolic BP (`ap_hi`)** | **143.17** *(Stage 2 Hypertension)* | **117.46** *(Normal)* | **129.66** *(Elevated/Pre-Hypertension)* |
| **Mean Diastolic BP (`ap_lo`)** | **89.97** | **76.65** | **82.82** |
| **Mean Cholesterol** | 1.52 *(Elevated)* | 1.11 *(Normal)* | **2.34** *(High)* |
| **Mean Glucose** | 1.08 *(Normal)* | 1.04 *(Normal)* | **2.74** *(High - Diabetic Profile)* |
| **Clinical Assessment** | Stage 2 Hypertension & Obesity | Normal Vitals / Low Risk | High Metabolic Risk (Lipid & Glucose) |
| **Clinical Recommendation** | Blood pressure monitoring, antihypertensive therapy, weight management. | Maintain healthy lifestyle, routine yearly checkups. | Targeted lipid panel, glucose monitoring, dietary & endocrinology consult. |

---

## 📁 Repository Structure

```text
Medical_Patient_Health_Clustering/
├── .gitignore               # Git ignore rules for virtualenv, logs, and cache
├── README.md                # Project documentation and evaluation results
├── data/
│   ├── cardio_train.csv     # Raw dataset
│   └── cleaned_data.csv    # Preprocessed dataset
├── explor/
│   └── explor_data.ipynb    # Exploratory Data Analysis (EDA) notebook
├── models/
│   ├── K_mean_model.pkl     # Saved K-Means trained model
│   ├── kmeans_scaler.pkl    # Fitted StandardScaler object
│   ├── k_evaluation.png     # Elbow method & Silhouette score comparison plot
│   └── patient_clusters_pca.png # 2D PCA cluster visualization plot
└── src/
    ├── k_means_train.py     # Training and cluster evaluation script
    └── predict.py           # Patient cluster prediction pipeline
```

---

## 🚀 How to Run the Code

### 1. Requirements & Setup
Make sure Python 3.9+ is installed. Activate the virtual environment or install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 2. Run K-Means Model Training & Evaluation
To execute the model evaluation pipeline, fit the K-Means model, display cluster metrics, and save evaluation plots:
```bash
python src/k_means_train.py
```
*Output visual graphs will be saved to `models/k_evaluation.png` and `models/patient_clusters_pca.png`.*

### 3. Run Inference / Patient Risk Prediction
To test patient cluster classification and clinical recommendations on sample patient data:
```bash
python src/predict.py
```

---

## 📈 Visualizations

1. **Elbow Method & Silhouette Scores (`models/k_evaluation.png`)**: Compares WCSS reduction and Silhouette validation across $K=2$ to $K=7$.
2. **2D PCA Cluster Projection (`models/patient_clusters_pca.png`)**: Visualizes patient cluster distributions along principal component axes.

---

## ⚠️ Disclaimer

> **Note**: This project is built solely for **educational practice and unsupervised machine learning purposes**. It is not intended for real-world medical diagnosis or clinical decision-making.

