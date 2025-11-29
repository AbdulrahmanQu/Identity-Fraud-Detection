# Machine Learning-Based Anomaly Detection for Identity Fraud Prevention

## 📌 Project Overview

This repository implements the anomaly detection pipeline described in
the paper **"Machine Learning-Based Anomaly Detection for Identity Fraud
Prevention"**. It addresses the limitations of traditional rule-based
IAM systems by deploying adaptive Machine Learning models to detect
sophisticated fraud patterns such as "impossible travel" and account
takeover (ATO) attempts.

## 🚀 Key Features

- **Synthetic Data Generation:** Simulates high-dimensional
  authentication logs including `geo_velocity`, `asn_risk`, and
  `device_rarity`.
- **Imbalance Mitigation:** Utilizes **SMOTE** to address extreme class imbalance.
- **Dual-Model Approach:**
  - **Random Forest (RF):** Interpretable baseline model.
  - **Deep Neural Network (DNN):** Designed to capture complex nonlinear
    interactions and maximize Recall.
- **Explainable AI (XAI):** Uses **SHAP** for transparent model decisions.

## 📂 Project Structure

- `main.py` — Full pipeline: data generation → training → evaluation  
- `requirements.txt` — Dependencies  
- `confusion_matrices.png` — Confusion matrix comparison  
- `roc_curve.png` — ROC/AUC performance visualization  
- `shap_summary.png` — SHAP feature importance visualization  

## 🛠️ Installation & Usage

1. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2. Run the pipeline:
    ```bash
    python main.py
    ```
    This generates the synthetic dataset, trains both models, prints
    reports, and saves evaluation plots.

---

## 📊 Methodology & Results

The implementation follows a rigorous pipeline: preprocessing,
stratified splitting, SMOTE balancing, and dual-model evaluation.

---

### 📉 Confusion Matrices

![Confusion Matrices](confusion_matrices.png)

- **Random Forest:** Perfect performance (0 FP, 0 FN)  
- **DNN:** Very strong performance with only **1 false negative**

---

### 🧪 ROC Curve (AUC Performance)

![ROC Curve](roc_curve.png)

Both models achieved **AUC > 0.99**, confirming strong sensitivity and
specificity.

---

### 🔍 SHAP Summary (Explainability)

![SHAP Summary](shap_summary.png)

SHAP confirms that `asn_risk` and `geo_velocity` are the most influential
fraud indicators.

---

## 📜 License

This project is part of academic research at Imam Muhammad Ibn Saud
Islamic University.
