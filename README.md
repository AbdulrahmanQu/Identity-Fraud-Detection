# Machine Learning-Based Anomaly Detection for Identity Fraud Prevention

## 📌 Project Overview

This repository implements the anomaly detection pipeline described in
the paper **"Machine Learning-Based Anomaly Detection for Identity Fraud
Prevention"**. It addresses the limitations of traditional rule-based
IAM systems by deploying adaptive Machine Learning models to detect
sophisticated fraud patterns such as "impossible travel" and account
takeover (ATO) attempts.

## 🚀 Key Features

-   **Synthetic Data Generation:** Simulates high-dimensional
    authentication logs including `geo_velocity`, `asn_risk`, and
    `device_rarity`.
-   **Imbalance Mitigation:** Utilizes **SMOTE** (Synthetic Minority
    Over-sampling Technique) to address the extreme class imbalance
    (\<1% fraud) typical in identity datasets.
-   **Dual-Model Approach:**
    -   **Random Forest (RF):** Serves as an interpretable baseline
        model.
    -   **Deep Neural Network (DNN):** A multi-layer perceptron designed
        to capture non-linear feature interactions and maximize Recall.
-   **Explainable AI (XAI):** Integrates **SHAP** analysis to ensure
    model decisions are audit-ready and transparent.

## 📂 Project Structure

-   `main.py`: The complete source code for data generation, training,
    and evaluation.
-   `requirements.txt`: List of Python libraries required to run the
    project.
-   `confusion_matrices.png`: Generated visualization of model accuracy.
-   `roc_curve.png`: Generated visualization of AUC performance.
-   `shap_summary.png`: Generated visualization of feature importance.

## 🛠️ Installation & Usage

1.  **Install Dependencies:**

    ``` bash
    pip install -r requirements.txt
    ```

2.  **Run the Pipeline:**

    ``` bash
    python main.py
    ```

    This will generate the synthetic dataset, train both models, print
    classification reports, and save the evaluation plots to the local
    directory.

## 📊 Methodology & Results

The implementation follows a rigorous pipeline involving preprocessing,
stratified splitting, and SMOTE balancing. The following visual results
confirm the efficacy of the proposed models.

### 1. Confusion Matrix Analysis

-   **Random Forest:** Achieved perfect separation (0 False Positives, 0
    False Negatives).
-   **Deep Neural Network:** Strong performance with only 1 False
    Negative.

### 2. ROC Curve Comparison

Both models achieved AUC \> 0.99, confirming excellent sensitivity and
specificity.

### 3. Feature Importance (Explainability)

SHAP analysis confirmed that `asn_risk` and `geo_velocity` are the
strongest predictors of fraud.

## 📜 License

This project is part of academic research at Imam Muhammad Ibn Saud
Islamic University.
