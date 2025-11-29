# filename: main.py

# ============================
# 1. IMPORT LIBRARIES
# ============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from tensorflow import keras
from tensorflow.keras import layers

# ============================
# 2. SYNTHETIC DATASET GENERATION
# ============================
# Simulating the features described in the Methodology section [cite: 103]
np.random.seed(42)
num_samples = 6000

print("Generating synthetic dataset...")

data = pd.DataFrame({
    # Behavioral: Excessive login attempts [cite: 111]
    "failed_logins": np.random.poisson(1, num_samples),
    
    # Temporal: Session duration deviations [cite: 110]
    "session_duration": np.random.normal(300, 100, num_samples).clip(30, 1200),
    
    # Contextual: Risk score associated with the Autonomous System Number [cite: 106]
    "asn_risk": np.random.uniform(0, 1, num_samples),
    
    # Device: Flag for device fingerprint changes/rarity [cite: 113]
    "device_change": np.random.binomial(1, 0.1, num_samples),
    
    # Spatial: Speed of travel between logins (Impossible Travel) [cite: 105]
    "geo_velocity": np.random.exponential(0.5, num_samples),
    
    # Temporal: Time of day login patterns [cite: 109]
    "time_of_day": np.random.uniform(0, 24, num_samples),
})

# Define 'Fraud' (Label = 1) based on high-risk thresholds to simulate attack patterns
data["label"] = (
    (data["failed_logins"] > 3) |
    (data["asn_risk"] > 0.85) |
    (data["geo_velocity"] > 2)
).astype(int)

print(f"Dataset Shape: {data.shape}")
print(f"Initial Fraud Count: {data['label'].sum()}")

# ============================
# 3. PREPROCESSING & IMBALANCE MITIGATION
# ============================
X = data.drop("label", axis=1)
y = data["label"]

# Stratified Split [cite: 61]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Normalization (Standard Scaler) [cite: 121]
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SMOTE: Synthetic Minority Over-sampling Technique 
print("Applying SMOTE to balance training data...")
sm = SMOTE(random_state=42)
X_train_bal, y_train_bal = sm.fit_resample(X_train_scaled, y_train)

print(f"Balanced Training Fraud Count: {sum(y_train_bal == 1)}")

# ============================
# 4. RANDOM FOREST (BENCHMARK MODEL)
# ============================
# Selected for interpretability and robustness [cite: 128]
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
rf.fit(X_train_bal, y_train_bal)

rf_pred = rf.predict(X_test_scaled)
rf_prob = rf.predict_proba(X_test_scaled)[:, 1]

print("--- Random Forest Report ---")
print(classification_report(y_test, rf_pred))

# ============================
# 5. DEEP NEURAL NETWORK (ADVANCED MODEL)
# ============================
# Designed to capture non-linear feature interactions [cite: 117]
print("\nTraining Deep Neural Network...")
dnn = keras.Sequential([
    layers.Input(shape=(X_train_bal.shape[1],)),
    layers.Dense(128, activation='relu'),      # Feature abstraction [cite: 134]
    layers.Dropout(0.3),                       # Regularization [cite: 135]
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

dnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
dnn.fit(X_train_bal, y_train_bal, epochs=15, batch_size=32, verbose=0)

dnn_prob = dnn.predict(X_test_scaled).ravel()
dnn_pred = (dnn_prob > 0.5).astype(int)

print("--- DNN Report ---")
print(classification_report(y_test, dnn_pred))

# ============================
# 6. VISUALIZATION (RESULTS)
# ============================
# Confusion Matrices
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt='d', cmap='Blues', ax=ax[0])
ax[0].set_title("Random Forest Confusion Matrix")
sns.heatmap(confusion_matrix(y_test, dnn_pred), annot=True, fmt='d', cmap='Blues', ax=ax[1])
ax[1].set_title("DNN Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrices.png") # Save for GitHub
plt.show()

# ROC Curve Comparison
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
dnn_fpr, dnn_tpr, _ = roc_curve(y_test, dnn_prob)

plt.figure(figsize=(8, 6))
plt.plot(rf_fpr, rf_tpr, label=f"RF AUC = {auc(rf_fpr, rf_tpr):.3f}")
plt.plot(dnn_fpr, dnn_tpr, label=f"DNN AUC = {auc(dnn_fpr, dnn_tpr):.3f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.savefig("roc_curve.png") # Save for GitHub
plt.show()

# SHAP Explainability [cite: 146]
print("\nGenerating SHAP explanation...")
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test_scaled)
shap.summary_plot(shap_values[1], X_test, plot_type="bar", show=False)
plt.savefig("shap_summary.png") # Save for GitHub
plt.show()

print("Execution Complete. Results saved as images.")
