"""
Graduate Employability Prediction System using Random Forest
============================================================
Kaggle Dataset 1: student_career_success_dataset.csv (50,000 rows, 29 columns)

Follows the exact 4 Phases in your Draw.io System Flowchart:
  Phase 1: Data Collection (Load 50,000 student records)
  Phase 2: Data Cleaning & Preprocessing
           - Step 1: Deduplication, drop PII ('Student_ID'), and remove Post-Placement
                     Target Leakage columns ('Company_Tier', 'Placement_Mode',
                     'Starting_Salary_USD', 'Career_Field', 'Employability_Score')
           - Step 2: Missing & Null Value Inspection
           - Step 3: Outlier & Range Validation (CGPA 0.0-4.0, Attendance 0-100%)
           - Step 4: Ordinal, Binary, & One-Hot Feature Encoding
           - Exports 'cleaned_50k_career_success.csv'
  Phase 3: Random Forest Modeling & Evaluation (80% Train = 40,000 / 20% Test = 10,000)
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
    print("PHASE 1: DATA COLLECTION (student_career_success_dataset.csv)")
    print("=" * 75)
    raw_file = "student_career_success_dataset.csv"
    df_raw = pd.read_csv(raw_file)
    print(f"Loaded '{raw_file}' successfully.")
    print(f"Initial Raw Dataset Shape: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")

    # =========================================================================
    # PHASE 2: DATA CLEANING & PREPROCESSING
    # =========================================================================
    print("\n" + "=" * 75)
    print("PHASE 2: DATA CLEANING & PREPROCESSING")
    print("=" * 75)
    df = df_raw.copy()

    # --- Step 1: Deduplication & Removing PII / Target Leakage Columns ---
    dup_count = df.duplicated().sum()
    print(f"[Step 1 - Deduplication & Column Filtering]")
    print(f"  • Duplicate rows found: {dup_count}")
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Why drop these columns?
    # - 'Student_ID' is a unique identifier (non-predictive PII).
    # - 'Company_Tier' ('No Company' for all unplaced students), 'Placement_Mode' ('Not Applicable'),
    #   'Starting_Salary_USD', 'Career_Field', and 'Employability_Score' are post-outcome/target-leakage
    #   variables recorded AFTER placement is already decided.
    cols_to_drop = [
        "Student_ID",
        "Company_Tier",
        "Placement_Mode",
        "Starting_Salary_USD",
        "Career_Field",
        "Employability_Score"
    ]
    df = df.drop(columns=cols_to_drop)
    print(f"  • Dropped PII & Post-Placement Leakage columns: {cols_to_drop}")
    print(f"  • Remaining columns ({df.shape[1]}): {list(df.columns)}")

    # --- Step 2: Missing & Null Value Check ---
    print(f"\n[Step 2 - Missing & Null Value Check]")
    df.replace(["", "NA", "N/A", "null"], np.nan, inplace=True)
    null_total = df.isnull().sum().sum()
    print(f"  • Missing/Null values found: {null_total}")
    if null_total > 0:
        df = df.dropna(subset=["Placement_Status"]).reset_index(drop=True)
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # --- Step 3: Outlier & Range Validation ---
    print(f"\n[Step 3 - Outlier & Range Validation]")
    invalid_cgpa = ((df["CGPA"] < 0.0) | (df["CGPA"] > 4.0)).sum()
    invalid_att = ((df["Attendance_Percentage"] < 0) | (df["Attendance_Percentage"] > 100)).sum()
    print(f"  • Out-of-bounds CGPA (<0.0 or >4.0): {invalid_cgpa}")
    print(f"  • Out-of-bounds Attendance (<0% or >100%): {invalid_att}")

    # --- Step 4: Feature Encoding ---
    print(f"\n[Step 4 - Feature Encoding for Random Forest]")
    # Ordinal encodings
    year_map = {"Freshman": 1, "Sophomore": 2, "Junior": 3, "Senior": 4}
    acad_map = {"Poor": 1, "Average": 2, "Good": 3, "Excellent": 4}
    eng_map = {"Basic": 1, "Intermediate": 2, "Advanced": 3}
    yes_no_map = {"No": 0, "Yes": 1}

    df["University_Year_Encoded"] = df["University_Year"].map(year_map)
    df["Academic_Performance_Encoded"] = df["Academic_Performance"].map(acad_map)
    df["English_Proficiency_Encoded"] = df["English_Proficiency"].map(eng_map)
    df["GitHub_Profile_Encoded"] = df["GitHub_Profile"].map(yes_no_map)
    df["Leadership_Experience_Encoded"] = df["Leadership_Experience"].map(yes_no_map)
    df["LinkedIn_Profile_Encoded"] = df["LinkedIn_Profile"].map(yes_no_map)
    df["Placed_Target"] = df["Placement_Status"].map({"Not Placed": 0, "Placed": 1})

    print(f"  • Target distribution (1=Placed/Employed, 0=Not Placed/Unemployed):")
    print(f"    {df['Placed_Target'].value_counts().to_dict()}")

    # Export cleaned dataset
    cleaned_file = "cleaned_50k_career_success.csv"
    df.to_csv(cleaned_file, index=False)
    print(f"  • Exported cleaned dataset to '{cleaned_file}' ({len(df):,} rows).")

    # Build Feature Matrix X (Academic Performance, Skills, Internships, Major/Degree)
    numeric_and_ordinal_cols = [
        "Age",
        "University_Year_Encoded",
        "Attendance_Percentage",
        "Study_Hours_Per_Week",
        "CGPA",
        "Academic_Performance_Encoded",
        "Programming_Skill",
        "Projects_Completed",
        "Certifications",
        "Hackathons",
        "GitHub_Profile_Encoded",
        "Internships",
        "Leadership_Experience_Encoded",
        "LinkedIn_Profile_Encoded",
        "Resume_Score",
        "Communication_Skills",
        "Teamwork",
        "Problem_Solving",
        "English_Proficiency_Encoded",
        "Interview_Score"
    ]
    X_nominal = pd.get_dummies(df[["Major", "Gender"]], drop_first=True, dtype=int)
    X = pd.concat([df[numeric_and_ordinal_cols], X_nominal], axis=1)
    y = df["Placed_Target"]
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
        n_estimators=150,
        max_depth=14,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nRandom Forest Test Accuracy (on {len(X_test):,} unseen students): {acc * 100:.2f}%")
    print("\nClassification Report (0 = Not Placed / Unemployed, 1 = Placed / Employed):")
    print(classification_report(y_test, y_pred, target_names=["Not Placed (0)", "Placed (1)"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(f"  True Not Placed (0): {cm[0][0]:,} correct, {cm[0][1]:,} misclassified")
    print(f"  True Placed     (1): {cm[1][1]:,} correct, {cm[1][0]:,} misclassified")

    # =========================================================================
    # PHASE 4: FEATURE IMPORTANCE
    # =========================================================================
    print("\n" + "=" * 75)
    print("PHASE 4: TOP 12 MOST INFLUENTIAL EMPLOYABILITY FACTORS")
    print("=" * 75)
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    for rank, (feat_name, imp_val) in enumerate(importances.head(12).items(), start=1):
        print(f"  {rank:2d}. {feat_name:<32} : {imp_val * 100:5.2f}%")


if __name__ == "__main__":
    main()

