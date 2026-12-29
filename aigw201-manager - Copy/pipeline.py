import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure output directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ==============================================================================
# STAGE 1: DATA INGESTION
# ==============================================================================
RAW_PATH = "data/Superstore.csv"
df = pd.read_csv(RAW_PATH, encoding="latin1")
print(f"[Stage 1] Loaded raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# ==============================================================================
# STAGE 2: DATA CLEANING
# ==============================================================================
# 2.1 Remove duplicate transactions (ignoring the unique Row ID column)
non_id_cols = [col for col in df.columns if col != "Row ID"]
dup_count = df.duplicated(subset=non_id_cols).sum()
df = df.drop_duplicates(subset=non_id_cols).copy()
print(f"[Stage 2] Duplicate transactions removed: {dup_count}")

# 2.2 Defensive missing-value handling (median for numeric, mode for categorical)
num_cols_raw = ["Sales", "Quantity", "Discount", "Profit"]
cat_cols_raw = ["Region", "Category", "Sub-Category", "Segment", "Ship Mode"]

missing_before = int(df[num_cols_raw + cat_cols_raw].isnull().sum().sum())
for col in num_cols_raw:
    df[col] = df[col].fillna(df[col].median())
for col in cat_cols_raw:
    df[col] = df[col].fillna(df[col].mode()[0])
print(f"[Stage 2] Missing values imputed: {missing_before}")

# 2.3 Parse DD-MM-YYYY date columns
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)

# ==============================================================================
# STAGE 3: FEATURE ENGINEERING
# ==============================================================================
df["ShipDays"] = (df["Ship Date"] - df["Order Date"]).dt.days.clip(lower=0)
df["OrderMonth"] = df["Order Date"].dt.month
df["OrderYear"] = df["Order Date"].dt.year
df["UnitPrice"] = df["Sales"] / df["Quantity"]

# Binary classification target: 1 = Profitable (Profit > 0), 0 = Loss (Profit <= 0)
df["IsProfitable"] = (df["Profit"] > 0).astype(int)

# Save full unclipped cleaned dataset for exact historical data analysis in Task 3
df.to_csv("data/cleaned_superstore.csv", index=False)
print(f"[Stage 3] Saved cleaned dataset for Task 3 analysis: {df.shape}")

# Cap extreme Sales outliers at the 99th percentile (Winsorization) for ML stability
# Done on a separate copy so historical sales totals remain untouched
sales_cap = df["Sales"].quantile(0.99)
outlier_count = int((df["Sales"] > sales_cap).sum())
df_ml = df.copy()
df_ml["Sales"] = df_ml["Sales"].clip(upper=sales_cap)
df_ml["UnitPrice"] = df_ml["Sales"] / df_ml["Quantity"]
print(f"[Stage 3] Capped {outlier_count} extreme Sales outliers (> ${sales_cap:.2f}) for ML training")

# ==============================================================================
# STAGE 4: DATA TRANSFORMATION, SCALING & MODEL PIPELINE
# ==============================================================================
numeric_features = ["Sales", "Quantity", "Discount", "ShipDays", "OrderMonth", "UnitPrice"]
categorical_features = ["Region", "Category", "Sub-Category", "Segment", "Ship Mode"]
features = numeric_features + categorical_features
target = "IsProfitable"

X = df_ml[features]
y = df_ml[target]

# Stratified split preserves the ~80.6% profitable / ~19.4% loss ratio in train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=14,
                min_samples_split=5,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)

# ==============================================================================
# MODEL TRAINING & EVALUATION
# ==============================================================================
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Model Evaluation Metrics (Test Set) ---")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-Score:  {f1:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Loss (0)", "Profitable (1)"]))

# Plot 1: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Loss (0)", "Profitable (1)"])
disp.plot(cmap="Blues", ax=ax, colorbar=False)
ax.set_title(f"Order Profitability Confusion Matrix (Acc = {acc:.2%})")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.close()

# Plot 2: Top 10 Feature Importances (great business insight for the report)
ohe_names = (
    model_pipeline.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .get_feature_names_out(categorical_features)
)
all_feature_names = np.concatenate([numeric_features, ohe_names])
importances = model_pipeline.named_steps["classifier"].feature_importances_
top_idx = np.argsort(importances)[-10:]

plt.figure(figsize=(7, 4.5))
plt.barh(all_feature_names[top_idx], importances[top_idx], color="#2a7b9b")
plt.xlabel("Importance Score")
plt.title("Top 10 Drivers of Order Profitability")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.close()

# ==============================================================================
# SAVE TRAINED ARTIFACT FOR TASK 3 & SUBMISSION LINK
# ==============================================================================
MODEL_PATH = "models/profitability_model.joblib"
joblib.dump(model_pipeline, MODEL_PATH)
print(f"Saved trained model pipeline to {MODEL_PATH}")
print("Saved evaluation charts to outputs/confusion_matrix.png and outputs/feature_importance.png")