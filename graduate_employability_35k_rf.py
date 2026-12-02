"""
Graduate Employability Prediction System using Random Forest (35,000+ Rows)
===========================================================================
Dataset: raw_graduate_data_35k.csv (35,450 rows -> Exceeds 30k minimum!)

Follows the exact 4 Phases in your Draw.io System Flowchart:
  Phase 1: Data Collection (Load 35,450 raw graduate records)
  Phase 2: Data Cleaning & Preprocessing
           - Step 1: Remove 450 duplicate rows & drop PII columns (Student_ID, Full_Name)
           - Step 2: Missing value treatment (Drop rows missing Target; Median/Mode imputation)
           - Step 3: Outlier handling (Fix impossible GPAs < 1.0 or > 4.0) & Text Standardization
           - Step 4: Ordinal & One-Hot Encoding + Save 'cleaned_graduate_data_35k.csv'
  Phase 3: Random Forest Modeling & Evaluation (80% Train / 20% Test Split)
  Phase 4: Feature Importance & Employability Prediction Output
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def main():
    print("=" * 72)
    print("PHASE 1: DATA COLLECTION (LOADING 35K+ RAW GRADUATE DATASET)")
    print("=" * 72)
    raw_file = "raw_graduate_data_35k.csv"
    df_raw = pd.read_csv(raw_file, keep_default_na=False, na_values=[""])
    print(f"Loaded '{raw_file}' successfully.")
    print(f"Initial Raw Dataset Shape: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")
    print("Raw Columns:", list(df_raw.columns))

    # =========================================================================
    # PHASE 2: DATA CLEANING & PREPROCESSING
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHASE 2: DATA CLEANING & PREPROCESSING")
    print("=" * 72)
    df = df_raw.copy()

    # --- Step 1: Deduplication & Dropping Irrelevant PII Columns ---
    dup_count = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[Step 1 - Deduplication & Filtering]")
    print(f"  • Removed {dup_count:,} duplicate rows -> {len(df):,} rows remaining.")

    pii_cols = ["Student_ID", "Full_Name"]
    df = df.drop(columns=pii_cols)
    print(f"  • Dropped non-predictive PII columns: {pii_cols}")

    # --- Step 2: Text Standardization (Before Mode Imputation) ---
    print("\n[Step 2 - Text Standardization]")
    print(f"  • Unique Degree_Program labels BEFORE cleaning: {df['Degree_Program'].nunique()}")
    degree_map = {
        "BSIT": "BSIT", "bsit": "BSIT", "B.S. in Information Technology": "BSIT", "BS Information Technology": "BSIT",
        "BSCS": "BSCS", "bscs": "BSCS", "BS Computer Science": "BSCS", "B.S. Computer Science": "BSCS",
        "BSIS": "BSIS", "bsis": "BSIS", "BS Information Systems": "BSIS",
        "BSBA": "BSBA", "bsba": "BSBA", "BS Business Administration": "BSBA",
        "BSED": "BSED", "bsed": "BSED", "BS Education": "BSED"
    }
    skill_map = {
        "Beginner": "Beginner", "beginner": "Beginner", "Basic": "Beginner",
        "Intermediate": "Intermediate", "intermediate": "Intermediate", "Interm.": "Intermediate",
        "Advanced": "Advanced", "advanced": "Advanced", "Adv.": "Advanced"
    }
    intern_map = {
        "Yes": "Yes", "yes": "Yes", "YES": "Yes", "Completed": "Yes",
        "No": "No", "no": "No", "NO": "No", "None": "No"
    }

    df["Degree_Program"] = df["Degree_Program"].map(degree_map)
    df["Technical_Skills_Level"] = df["Technical_Skills_Level"].map(skill_map)
    df["Internship_Completed"] = df["Internship_Completed"].map(intern_map)
    print(f"  • Unique Degree_Program labels AFTER cleaning : {df['Degree_Program'].nunique()} {df['Degree_Program'].dropna().unique().tolist()}")

    # --- Step 3: Outlier Detection & Missing Value Treatment ---
    print("\n[Step 3 - Outlier Handling & Missing Value Imputation]")
    # Detect impossible GPA outliers (< 1.00 or > 4.00) and set to NaN for median imputation
    invalid_gpa_mask = (df["GPA"] < 1.00) | (df["GPA"] > 4.00)
    outlier_count = invalid_gpa_mask.sum()
    df.loc[invalid_gpa_mask, "GPA"] = np.nan
    print(f"  • Detected & flagged {outlier_count:,} invalid GPA outliers (<1.0 or >4.0).")

    print("  • Missing values per column before imputation:")
    for col, n_miss in df.isnull().sum().items():
        if n_miss > 0:
            print(f"      - {col:<28}: {n_miss:,} missing")

    # Drop rows where Target ('Employment_Status') is missing
    missing_target = df["Employment_Status"].isnull().sum()
    df = df.dropna(subset=["Employment_Status"]).reset_index(drop=True)
    print(f"  • Dropped {missing_target:,} rows with missing Target ('Employment_Status').")

    # Numerical Imputation (Median)
    gpa_median = df["GPA"].median()
    comm_median = df["Communication_Skills_Score"].median()
    df["GPA"] = df["GPA"].fillna(gpa_median).round(2)
    df["Communication_Skills_Score"] = df["Communication_Skills_Score"].fillna(comm_median).round(1)

    # Categorical Imputation (Mode)
    skill_mode = df["Technical_Skills_Level"].mode()[0]
    intern_mode = df["Internship_Completed"].mode()[0]
    df["Technical_Skills_Level"] = df["Technical_Skills_Level"].fillna(skill_mode)
    df["Internship_Completed"] = df["Internship_Completed"].fillna(intern_mode)
    print(f"  • Imputed numerical nulls with Median (GPA={gpa_median:.2f}, Comm_Score={comm_median:.1f}).")
    print(f"  • Imputed categorical nulls with Mode (Skills='{skill_mode}', Internship='{intern_mode}').")
    print(f"  • Remaining Missing Values: {df.isnull().sum().sum()}")

    # --- Step 4: Feature Encoding ---
    print("\n[Step 4 - Feature Encoding]")
    df["Tech_Skills_Encoded"] = df["Technical_Skills_Level"].map({"Beginner": 1, "Intermediate": 2, "Advanced": 3})
    df["Internship_Encoded"] = df["Internship_Completed"].map({"No": 0, "Yes": 1})
    df["Employed_Target"] = df["Employment_Status"].map({"Unemployed": 0, "Employed": 1})

    cleaned_file = "cleaned_graduate_data_35k.csv"
    df.to_csv(cleaned_file, index=False)
    print(f"  • Exported cleaned dataset to '{cleaned_file}' ({len(df):,} clean rows).")

    # Build Feature Matrix X and Target y
    X_numeric = df[[
        "GPA",
        "Tech_Skills_Encoded",
        "Communication_Skills_Score",
        "Internship_Encoded",
        "Internship_Hours",
        "Certifications_Count"
    ]]
    X_degree = pd.get_dummies(df["Degree_Program"], prefix="Degree", dtype=int)
    X = pd.concat([X_numeric, X_degree], axis=1)
    y = df["Employed_Target"]
    print(f"  • Final Feature Matrix X shape: {X.shape[0]:,} rows x {X.shape[1]} features")

    # =========================================================================
    # PHASE 3: RANDOM FOREST MODELING & EVALUATION
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHASE 3: RANDOM FOREST MODELING & EVALUATION")
    print("=" * 72)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Dataset Split: Training Set = {len(X_train):,} rows (80%) | Testing Set = {len(X_test):,} rows (20%)")

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nRandom Forest Test Accuracy (on {len(X_test):,} unseen graduates): {acc * 100:.2f}%")
    print("\nClassification Report (0 = Unemployed, 1 = Employed):")
    print(classification_report(y_test, y_pred, target_names=["Unemployed (0)", "Employed (1)"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(f"  True Unemployed (0): {cm[0][0]:,} correct, {cm[0][1]:,} misclassified")
    print(f"  True Employed   (1): {cm[1][1]:,} correct, {cm[1][0]:,} misclassified")

    # =========================================================================
    # PHASE 4: FEATURE IMPORTANCE & PREDICTION OUTPUT
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHASE 4: KEY EMPLOYABILITY FACTORS (FEATURE IMPORTANCE)")
    print("=" * 72)

    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    for rank, (feat_name, imp_val) in enumerate(importances.items(), start=1):
        print(f"  {rank:2d}. {feat_name:<30} : {imp_val * 100:5.2f}%")


if __name__ == "__main__":
    main()
