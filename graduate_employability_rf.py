"""
Graduate Employability Prediction System using Random Forest
============================================================
Initial Code (Test 1: Using graduate_data.csv)

This script follows the exact 4 phases in your Draw.io System Flowchart:
  Phase 1: Data Collection (Load raw graduate_data.csv)
  Phase 2: Data Cleaning & Preprocessing
           - Step 1: Schema inspection, whitespace trimming, & duplicate removal
           - Step 2: Text standardization (fixing 'BSc In CSE', 'BSC in EEE')
           - Step 3: Missing & ambiguous survey value treatment ('Prefer not to say', 'part_time')
           - Step 4: Ordinal & One-Hot Encoding + Target binary mapping
           - Exports 'cleaned_graduate_data.csv'
  Phase 3: Random Forest Modeling & Evaluation (80/20 Train-Test Split)
  Phase 4: Feature Importance & Sample Graduate Employability Prediction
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
    print("=" * 70)
    print("PHASE 1: DATA COLLECTION (LOADING RAW DATASET)")
    print("=" * 70)
    raw_file = "graduate_data.csv"
    df_raw = pd.read_csv(raw_file)
    print(f"Loaded '{raw_file}' successfully.")
    print(f"Initial Shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    print("Raw Columns:", list(df_raw.columns))

    # =========================================================================
    # PHASE 2: DATA CLEANING & PREPROCESSING
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: DATA CLEANING & PREPROCESSING")
    print("=" * 70)
    df = df_raw.copy()

    # --- Step 1: Strip whitespace & Remove Duplicate Rows ---
    df.columns = [col.strip() for col in df.columns]
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    dup_count = df.duplicated().sum()
    print(f"[Step 1 - Deduplication] Duplicate rows found: {dup_count}")
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # --- Step 2: Text Standardization (Fixing inconsistent degree labels) ---
    print("\n[Step 2 - Text Standardization]")
    print(f"  Unique 'Current Study' count BEFORE cleaning: {df['Current Study'].nunique()}")
    print("  Typos detected: 'BSc In CSE' vs 'BSc in CSE', 'BSC in EEE' vs 'BSc in EEE'")

    degree_corrections = {
        "BSc In CSE": "BSc in CSE",
        "BSC in EEE": "BSc in EEE",
    }
    df["Current Study"] = df["Current Study"].replace(degree_corrections)
    print(f"  Unique 'Current Study' count AFTER cleaning : {df['Current Study'].nunique()}")

    # --- Step 3: Missing & Ambiguous Survey Value Treatment ---
    print("\n[Step 3 - Missing & Ambiguous Survey Value Treatment]")
    df.replace(["", "NA", "N/A", "null", "None"], np.nan, inplace=True)
    print(f"  Explicit NaN values across columns: {df.isnull().sum().sum()}")

    # Impute ambiguous 'Prefer not to say' in Gender with the Mode
    ambiguous_gender = (df["Gender"] == "Prefer not to say").sum()
    if ambiguous_gender > 0:
        gender_mode = df.loc[df["Gender"] != "Prefer not to say", "Gender"].mode()[0]
        df["Gender"] = df["Gender"].replace("Prefer not to say", gender_mode)
        print(f"  Imputed {ambiguous_gender} 'Prefer not to say' entries in Gender -> '{gender_mode}' (Mode).")

    # Filter Target Variable ('Employment Status') to strict binary classes ('yes' vs 'no')
    # Our proposal predicts strict Employed ('yes') vs Unemployed ('no');
    # removing ambiguous 'part_time' records sharpens binary classification.
    print(f"  Raw 'Employment Status' counts: {df['Employment Status'].value_counts().to_dict()}")
    df = df[df["Employment Status"].isin(["yes", "no"])].copy().reset_index(drop=True)
    df["Employed_Target"] = (df["Employment Status"] == "yes").astype(int)
    print(f"  Cleaned Binary Target counts (1=Employed, 0=Unemployed): {df['Employed_Target'].value_counts().to_dict()}")

    # --- Step 4: Feature Encoding (Ordinal & One-Hot Encoding) ---
    print("\n[Step 4 - Feature Encoding for Random Forest]")
    cgpa_map = {"2.50-3.00": 1, "3.01-3.30": 2, "3.31-3.60": 3, "3.61-4.00": 4}
    internship_map = {"none": 0, "1-3": 1, "3-6": 2, "6_more": 3}
    wkly_skill_map = {"0": 0, "1-3": 1, "4-7": 2, "8-10": 3}
    age_map = {"18-22": 1, "23-26": 2, "27-30": 3, "30+": 4}

    df["CGPA_Encoded"] = df["CGPA"].map(cgpa_map)
    df["Internship_Encoded"] = df["Internship"].map(internship_map)
    df["Weekly_Skill_Hours_Encoded"] = df["wkly_dev_skill"].map(wkly_skill_map)
    df["Age_Group_Encoded"] = df["Age Group"].map(age_map)

    # Save cleaned dataset to CSV
    cleaned_csv_path = "cleaned_graduate_data.csv"
    df.to_csv(cleaned_csv_path, index=False)
    print(f"  Saved cleaned dataset to '{cleaned_csv_path}' ({len(df)} rows).")

    # Build feature matrix X from core academic & employability features in Proposal PDF
    feature_cols = [
        "CGPA_Encoded",
        "Internship_Encoded",
        "Weekly_Skill_Hours_Encoded",
        "Age_Group_Encoded",
        "Current Study",
        "Field",
        "Skill Type",
        "University Type",
        "Education System"
    ]
    X = pd.get_dummies(df[feature_cols], drop_first=True, dtype=int)
    y = df["Employed_Target"]
    print(f"  Final Encoded Feature Matrix X shape: {X.shape}")

    # =========================================================================
    # PHASE 3: RANDOM FOREST MODELING & EVALUATION
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 3: RANDOM FOREST MODELING & EVALUATION")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Dataset Split: Training Set = {len(X_train)} rows (80%) | Testing Set = {len(X_test)} rows (20%)")

    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nRandom Forest Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report (0 = Unemployed, 1 = Employed):")
    print(classification_report(y_test, y_pred, target_names=["Unemployed (0)", "Employed (1)"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(f"  True Unemployed (0): {cm[0][0]} correct, {cm[0][1]} misclassified")
    print(f"  True Employed   (1): {cm[1][1]} correct, {cm[1][0]} misclassified")

    # =========================================================================
    # PHASE 4: FEATURE IMPORTANCE & PREDICTION OUTPUT
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 4: KEY EMPLOYABILITY FACTORS (FEATURE IMPORTANCE)")
    print("=" * 70)

    importances = pd.Series(rf_model.feature_importances_, index=X.columns)
    top_10_features = importances.sort_values(ascending=False).head(10)
    print("Top 10 Most Influential Factors in Predicting Employability:")
    for rank, (feat_name, imp_val) in enumerate(top_10_features.items(), start=1):
        print(f"  {rank:2d}. {feat_name:<35} : {imp_val * 100:5.2f}%")


if __name__ == "__main__":
    main()
