"""
train_ui_models.py
Trains and saves the two high-accuracy 10k-50k Random Forest models + metadata + charts:
  1. 50K Kaggle Sample (graduates_50k_kaggle.csv -> 50,000 raw / 37,564 cleaned rows -> ~90.4% Acc)
  2. 35K University Graduate Dataset (raw_graduate_data_35k.csv -> 35,450 raw / 34,880 cleaned rows -> ~92.5% Acc)

Outputs:
  - models/rf_50k_kaggle.joblib
  - models/rf_35k_uni.joblib
  - models/metadata.json
  - 50k_kaggle_rf_charts.png
  - 35k_rf_charts.png
"""

import json
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix


def save_chart(title_prefix, acc, cm, class_names, top_importances, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    ax1 = axes[0]
    feats = top_importances.index[::-1]
    vals = (top_importances.values[::-1]) * 100
    colors = plt.cm.Blues(np.linspace(0.45, 0.88, len(feats)))
    bars = ax1.barh(feats, vals, color=colors, edgecolor="#1A365D", height=0.66)
    ax1.set_title(f"{title_prefix}\nTop Employability Factors (Feature Importance)", fontsize=12, fontweight="bold", color="#1A365D", pad=12)
    ax1.set_xlabel("Relative Importance (%)", fontsize=11, fontweight="bold", color="#2D3748")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(vals) * 1.24)
    for bar, v in zip(bars, vals):
        ax1.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
                 va="center", ha="left", fontsize=9.5, fontweight="bold", color="#1A202C")

    ax2 = axes[1]
    ax2.imshow(cm, interpolation="nearest", cmap="Greens")
    ax2.set_title(f"Random Forest Confusion Matrix\n(Test Accuracy: {acc * 100:.2f}%)", fontsize=12, fontweight="bold", color="#22543D", pad=12)
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(class_names, fontsize=10.5, fontweight="bold")
    ax2.set_yticklabels(class_names, fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Predicted Label", fontsize=11, fontweight="bold", color="#2D3748")
    ax2.set_ylabel("Actual Label", fontsize=11, fontweight="bold", color="#2D3748")

    total = cm.sum()
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = (cm[i, j] / total) * 100
            lbl = "True Neg" if (i == 0 and j == 0) else ("True Pos" if (i == 1 and j == 1) else ("False Pos" if i == 0 else "False Neg"))
            ax2.text(j, i, f"{lbl}\n{cm[i, j]:,}\n({pct:.1f}%)",
                     ha="center", va="center", fontsize=11, fontweight="bold",
                     color="white" if cm[i, j] > thresh else "#1A202C")

    plt.tight_layout(pad=2.5)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_50k_kaggle_model():
    print("[1/2] Training 50K Kaggle Sample model (graduates_50k_kaggle.csv)...")
    df_raw = pd.read_csv("graduates_50k_kaggle.csv")
    raw_rows, raw_cols = df_raw.shape
    dup_count = int(df_raw.duplicated().sum())

    df = df_raw.drop_duplicates().reset_index(drop=True)
    missing_job_sector = int(df["Job_Sector"].isnull().sum())
    df = df.drop(columns=["Job_Sector", "Salary"])

    df = df[df["Employment_Status"].isin(["Employed", "Unemployed"])].copy().reset_index(drop=True)
    df["Employed_Target"] = (df["Employment_Status"] == "Employed").astype(int)

    invalid_gpa = int(((df["GPA"] < 0.0) | (df["GPA"] > 4.0)).sum())
    df["GPA"] = df["GPA"].clip(lower=0.0, upper=4.0)

    edu_map = {"Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}
    lang_map = {"Basic": 1, "Intermediate": 2, "Advanced": 3, "Fluent": 4}
    rank_map = {"Low": 1, "Medium": 2, "High": 3}
    intern_map = {"No": 0, "Yes": 1}

    df["Education_Level_Encoded"] = df["Education_Level"].map(edu_map)
    df["Language_Proficiency_Encoded"] = df["Language_Proficiency"].map(lang_map)
    df["University_Ranking_Encoded"] = df["University_Ranking"].map(rank_map)
    df["Internship_Encoded"] = df["Internship_Experience"].map(intern_map)

    numeric_and_ordinal_cols = [
        "GPA", "Internship_Encoded", "Education_Level_Encoded",
        "Language_Proficiency_Encoded", "University_Ranking_Encoded",
        "Age", "Years_Since_Graduation"
    ]
    X_nominal = pd.get_dummies(df[["Field_of_Study"]], drop_first=True, dtype=int)
    X = pd.concat([df[numeric_and_ordinal_cols], X_nominal], axis=1)
    y = df["Employed_Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    save_chart(
        "50K Kaggle Graduates Sample (graduates_50k_kaggle.csv)",
        acc, cm, ["Unemployed (0)", "Employed (1)"], importances.head(8),
        "50k_kaggle_rf_charts.png"
    )

    joblib.dump({"model": rf, "feature_columns": list(X.columns)}, "models/rf_50k_kaggle.joblib", compress=3)
    print(f"  -> Saved models/rf_50k_kaggle.joblib (Accuracy: {acc*100:.2f}%)")

    return {
        "id": "50k_kaggle",
        "title": "50K Kaggle Graduates Dataset",
        "file": "graduates_50k_kaggle.csv",
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "cleaned_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(acc) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, y_pred)) * 100, 2),
        "chart_url": "/charts/50k_kaggle_rf_charts.png",
        "cleaning_steps": [
            f"Deduplication: Scanned {raw_rows:,} rows ({dup_count} duplicates removed).",
            f"Missing & Leakage Removal: Dropped Job_Sector ({missing_job_sector:,} missing / 47.8% null) and post-employment Salary.",
            f"Outlier Capping & Binary Filtering: Capped {invalid_gpa:,} GPA outliers (>4.0) to 4.00; filtered Target to Employed vs. Unemployed ({len(df):,} rows).",
            "Feature Encoding & Selection: Ordinal-encoded Education_Level, Language_Proficiency, University_Ranking; binary-encoded Internship; one-hot encoded Field_of_Study."
        ],
        "top_features": [
            {"name": k, "importance": round(float(v) * 100, 2)}
            for k, v in importances.head(8).items()
        ]
    }


def train_35k_uni_model():
    print("[2/2] Training 35K University Graduate model (raw_graduate_data_35k.csv)...")
    df_raw = pd.read_csv("raw_graduate_data_35k.csv", keep_default_na=False, na_values=[""])
    raw_rows, raw_cols = df_raw.shape
    dup_count = int(df_raw.duplicated().sum())

    df = df_raw.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["Student_ID", "Full_Name"])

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

    invalid_gpa = int(((df["GPA"] < 1.0) | (df["GPA"] > 4.0)).sum())
    df.loc[(df["GPA"] < 1.0) | (df["GPA"] > 4.0), "GPA"] = np.nan

    missing_target = int(df["Employment_Status"].isnull().sum())
    df = df.dropna(subset=["Employment_Status"]).reset_index(drop=True)

    df["GPA"] = df["GPA"].fillna(df["GPA"].median()).round(2)
    df["Communication_Skills_Score"] = df["Communication_Skills_Score"].fillna(df["Communication_Skills_Score"].median()).round(1)
    df["Technical_Skills_Level"] = df["Technical_Skills_Level"].fillna(df["Technical_Skills_Level"].mode()[0])
    df["Internship_Completed"] = df["Internship_Completed"].fillna(df["Internship_Completed"].mode()[0])

    df["Tech_Skills_Encoded"] = df["Technical_Skills_Level"].map({"Beginner": 1, "Intermediate": 2, "Advanced": 3})
    df["Internship_Encoded"] = df["Internship_Completed"].map({"No": 0, "Yes": 1})
    df["Employed_Target"] = df["Employment_Status"].map({"Unemployed": 0, "Employed": 1})

    X_num = df[[
        "GPA", "Tech_Skills_Encoded", "Communication_Skills_Score",
        "Internship_Encoded", "Internship_Hours", "Certifications_Count"
    ]]
    X_deg = pd.get_dummies(df["Degree_Program"], prefix="Degree", dtype=int)
    X = pd.concat([X_num, X_deg], axis=1)
    y = df["Employed_Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=10, min_samples_split=5, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    save_chart(
        "35K University Graduates Dataset (raw_graduate_data_35k.csv)",
        acc, cm, ["Unemployed (0)", "Employed (1)"], importances.head(8),
        "35k_rf_charts.png"
    )

    joblib.dump({"model": rf, "feature_columns": list(X.columns)}, "models/rf_35k_uni.joblib", compress=3)
    print(f"  -> Saved models/rf_35k_uni.joblib (Accuracy: {acc*100:.2f}%)")

    return {
        "id": "35k_uni",
        "title": "35K University Graduates Dataset",
        "file": "raw_graduate_data_35k.csv",
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "cleaned_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(acc) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred)) * 100, 2),
        "recall": round(float(recall_score(y_test, y_pred)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, y_pred)) * 100, 2),
        "chart_url": "/charts/35k_rf_charts.png",
        "cleaning_steps": [
            f"Deduplication & PII Removal: Removed {dup_count:,} duplicate rows and dropped Student_ID & Full_Name.",
            "Text Standardization: Standardized 17 inconsistent Degree_Program typos ('bsit', 'B.S. in Information Technology') into 5 clean codes (BSIT, BSCS, BSIS, BSBA, BSED).",
            f"Outlier & Missing Value Treatment: Flagged {invalid_gpa:,} impossible GPAs (<1.0 or >4.0), dropped {missing_target:,} rows missing Employment_Status, and imputed remaining nulls with Median/Mode.",
            "Feature Encoding: Ordinal-encoded Technical_Skills_Level (1–3), binary-encoded Internship & Target, one-hot encoded Degree_Program."
        ],
        "top_features": [
            {"name": k, "importance": round(float(v) * 100, 2)}
            for k, v in importances.head(8).items()
        ]
    }


def main():
    os.makedirs("models", exist_ok=True)
    meta = {
        "50k_kaggle": train_50k_kaggle_model(),
        "35k_uni": train_35k_uni_model()
    }
    with open("models/metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("All 10k-50k high-accuracy models, metadata, and charts saved!")


if __name__ == "__main__":
    main()
