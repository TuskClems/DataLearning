"""
Graduate Employability Prediction System using Random Forest
============================================================
Kaggle Dataset 2: dataset.csv (International Graduates Employment Dataset — 300,000 rows)

Follows the exact 4 Phases in your Draw.io System Flowchart:
  Phase 1: Data Collection (Load 300,000 graduate records)
  Phase 2: Data Cleaning & Preprocessing
           - Step 1: Remove duplicate rows (3 duplicates found)
           - Step 2: Handle column with >47% missing values & post-employment leakage
                     ('Job_Sector' has 143,356 NaNs; 'Salary' is post-employment leakage)
           - Step 3: Filter Target ('Employment_Status') from 3 classes ('Employed',
                     'Unemployed', 'Continuing Education') to binary Labor Market outcome
                     ('Employed' = 1 vs 'Unemployed' = 0 -> 225,380 clean records)
           - Step 4: Ordinal & One-Hot Feature Encoding
           - Exports 'cleaned_300k_graduates.csv'
  Phase 3: Random Forest Modeling & Evaluation (80% Train = 180,304 / 20% Test = 45,076)
  Phase 4: Feature Importance Ranking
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
    print("=" * 75)
    print("PHASE 1: DATA COLLECTION (dataset.csv — 300,000 ROWS)")
    print("=" * 75)
    raw_file = "dataset.csv"
    df_raw = pd.read_csv(raw_file)
    print(f"Loaded '{raw_file}' successfully.")
    print(f"Initial Raw Dataset Shape: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")
    print("Raw Columns:", list(df_raw.columns))

    # =========================================================================
    # PHASE 2: DATA CLEANING & PREPROCESSING
    # =========================================================================
    print("\n" + "=" * 75)
    print("PHASE 2: DATA CLEANING & PREPROCESSING")
    print("=" * 75)
    df = df_raw.copy()

    # --- Step 1: Deduplication ---
    dup_count = df.duplicated().sum()
    print(f"[Step 1 - Deduplication]")
    print(f"  • Duplicate rows found: {dup_count}")
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  • Removed {dup_count} duplicate rows -> {len(df):,} rows remaining.")

    # --- Step 2: Missing Value Inspection & Post-Outcome Leakage Removal ---
    print(f"\n[Step 2 - Missing Values & Post-Outcome Leakage Removal]")
    null_counts = df.isnull().sum()
    for col, n_miss in null_counts.items():
        if n_miss > 0:
            pct = (n_miss / len(df)) * 100
            print(f"  • Column '{col}' has {n_miss:,} missing values ({pct:.1f}% missing).")

    # 'Job_Sector' is missing for all Unemployed/Continuing Education rows (47.8% null)
    # and 'Salary' is only non-zero for Employed graduates (post-employment leakage).
    drop_cols = ["Job_Sector", "Salary"]
    df = df.drop(columns=drop_cols)
    print(f"  • Dropped high-null/post-employment leakage columns: {drop_cols}")

    # --- Step 3: Target Variable Cleaning & Standardization ---
    print(f"\n[Step 3 - Target Standardization & Outlier Check]")
    print(f"  • Raw 'Employment_Status' counts: {df['Employment_Status'].value_counts().to_dict()}")
    # Filter to graduates actively in the job market ('Employed' vs 'Unemployed')
    df = df[df["Employment_Status"].isin(["Employed", "Unemployed"])].copy().reset_index(drop=True)
    df["Employed_Target"] = (df["Employment_Status"] == "Employed").astype(int)
    print(f"  • Filtered to binary labor-market target ({len(df):,} rows): "
          f"{df['Employed_Target'].value_counts().to_dict()}")

    # Validate & cap out-of-bounds GPA outliers (> 4.00 or < 0.00)
    invalid_gpa = ((df["GPA"] < 0.0) | (df["GPA"] > 4.0)).sum()
    print(f"  • Out-of-bounds GPA outliers (<0.0 or >4.0) detected: {invalid_gpa:,}")
    if invalid_gpa > 0:
        df["GPA"] = df["GPA"].clip(lower=0.0, upper=4.0)
        print(f"  • Capped {invalid_gpa:,} GPA outliers to valid [0.00, 4.00] scale.")

    # --- Step 4: Feature Encoding ---
    print(f"\n[Step 4 - Feature Encoding for Random Forest]")
    edu_map = {"Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}
    lang_map = {"Basic": 1, "Intermediate": 2, "Advanced": 3, "Fluent": 4}
    rank_map = {"Low": 1, "Medium": 2, "High": 3}
    intern_map = {"No": 0, "Yes": 1}

    df["Education_Level_Encoded"] = df["Education_Level"].map(edu_map)
    df["Language_Proficiency_Encoded"] = df["Language_Proficiency"].map(lang_map)
    df["University_Ranking_Encoded"] = df["University_Ranking"].map(rank_map)
    df["Internship_Encoded"] = df["Internship_Experience"].map(intern_map)

    cleaned_file = "cleaned_300k_graduates.csv"
    df.to_csv(cleaned_file, index=False)
    print(f"  • Exported cleaned dataset to '{cleaned_file}' ({len(df):,} rows).")

    numeric_and_ordinal_cols = [
        "GPA",
        "Internship_Encoded",
        "Education_Level_Encoded",
        "Language_Proficiency_Encoded",
        "University_Ranking_Encoded",
        "Age",
        "Years_Since_Graduation"
    ]
    nominal_cols = [
        "Field_of_Study",
        "Visa_Type",
        "Gender",
        "Region_of_Study",
        "Country_of_Origin"
    ]
    X_nominal = pd.get_dummies(df[nominal_cols], drop_first=True, dtype=int)
    X = pd.concat([df[numeric_and_ordinal_cols], X_nominal], axis=1)
    y = df["Employed_Target"]
    print(f"  • Final Feature Matrix X shape: {X.shape[0]:,} rows x {X.shape[1]} features")

    # =========================================================================
    # PHASE 3: RANDOM FOREST MODELING & EVALUATION
    # =========================================================================
    print("\n" + "=" * 75)
    print("PHASE 3: RANDOM FOREST MODELING & EVALUATION")
    print("=" * 75)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Dataset Split: Training Set = {len(X_train):,} rows (80%) | Testing Set = {len(X_test):,} rows (20%)")

    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=14,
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
    # PHASE 4: FEATURE IMPORTANCE
    # =========================================================================
    print("\n" + "=" * 75)
    print("PHASE 4: TOP 10 MOST INFLUENTIAL EMPLOYABILITY FACTORS")
    print("=" * 75)
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    for rank, (feat_name, imp_val) in enumerate(importances.head(10).items(), start=1):
        print(f"  {rank:2d}. {feat_name:<32} : {imp_val * 100:5.2f}%")


if __name__ == "__main__":
    main()
