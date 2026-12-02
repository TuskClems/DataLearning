"""
Graduate Employability Prediction System using Random Forest
============================================================
Test 2: Using Student-Employability-Datasets.xlsx (Philippine Dataset, 2,982 rows)

Reads 'Student-Employability-Datasets.xlsx' directly (using built-in XML/ZIP parser
so no extra Excel library is required), cleans the dataset, saves
'cleaned_student_employability_ph.csv', and trains a Random Forest Classifier.
"""

import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def load_xlsx_to_dataframe(xlsx_path: str) -> pd.DataFrame:
    """Reads the first worksheet of an .xlsx file into a pandas DataFrame."""
    with zipfile.ZipFile(xlsx_path) as z:
        ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ns_uri = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        strings = ["".join(t.itertext()) for t in ss.findall(f"{{{ns_uri}}}si")]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        ns = {"m": ns_uri}
        rows = []
        for r in sheet.findall(".//m:row", ns):
            vals = []
            for c in r.findall("m:c", ns):
                t = c.attrib.get("t")
                v = c.find("m:v", ns)
                val = strings[int(v.text)] if (t == "s" and v is not None) else (v.text if v is not None else "")
                vals.append(val)
            rows.append(vals)
    return pd.DataFrame(rows[1:], columns=rows[0])


def main():
    print("=" * 72)
    print("PHASE 1: DATA COLLECTION (STUDENT-EMPLOYABILITY-DATASETS.XLSX)")
    print("=" * 72)
    xlsx_file = "Student-Employability-Datasets.xlsx"
    df_raw = load_xlsx_to_dataframe(xlsx_file)
    print(f"Loaded '{xlsx_file}' successfully.")
    print(f"Initial Shape: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")
    print("Raw Columns:", list(df_raw.columns))

    # =========================================================================
    # PHASE 2: DATA CLEANING & PREPROCESSING
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHASE 2: DATA CLEANING & PREPROCESSING")
    print("=" * 72)
    df = df_raw.copy()

    # Step 1: Drop PII / Non-predictive identifier ('Name of Student')
    if "Name of Student" in df.columns:
        df = df.drop(columns=["Name of Student"])
        print("[Step 1 - Column Filtering] Dropped non-predictive PII column: 'Name of Student'")

    # Step 2: Convert rating columns to numeric & check for nulls/outliers
    feature_cols = [c for c in df.columns if c != "CLASS"]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_count = df.isnull().sum().sum()
    print(f"[Step 2 - Missing Value Check] Missing values found: {missing_count}")
    if missing_count > 0:
        df = df.fillna(df.median(numeric_only=True))

    # Step 3: Encode Target ('CLASS': 'Employable' -> 1, 'LessEmployable' -> 0)
    df["CLASS"] = df["CLASS"].astype(str).str.strip()
    print(f"[Step 3 - Target Encoding] Raw CLASS counts: {df['CLASS'].value_counts().to_dict()}")
    df["Employable_Target"] = (df["CLASS"] == "Employable").astype(int)

    cleaned_path = "cleaned_student_employability_ph.csv"
    df.to_csv(cleaned_path, index=False)
    print(f"[Step 4 - Export] Saved cleaned dataset to '{cleaned_path}' ({len(df):,} rows).")

    X = df[feature_cols]
    y = df["Employable_Target"]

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

    rf_model = RandomForestClassifier(n_estimators=150, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nRandom Forest Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report (0 = LessEmployable, 1 = Employable):")
    print(classification_report(y_test, y_pred, target_names=["LessEmployable (0)", "Employable (1)"]))

    # =========================================================================
    # PHASE 4: FEATURE IMPORTANCE
    # =========================================================================
    print("=" * 72)
    print("PHASE 4: KEY EMPLOYABILITY FACTORS (FEATURE IMPORTANCE)")
    print("=" * 72)
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    for rank, (feat_name, imp_val) in enumerate(importances.items(), start=1):
        print(f"  {rank:2d}. {feat_name:<30} : {imp_val * 100:5.2f}%")


if __name__ == "__main__":
    main()

