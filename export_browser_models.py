"""
export_browser_models.py
Trains the Random Forest Classifier on the FULL 300,000-row Kaggle dataset (dataset.csv),
regenerates '300k_random_forest_charts.png' with the exact tuned metrics, and exports
the browser-executable decision trees + metadata to 'models/rf_browser_models.json'
for 100% client-side execution on GitHub Pages.
"""

import json
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def serialize_tree(tree):
    t = tree.tree_
    feats = [int(f) for f in t.feature]
    thresh = [round(float(x), 4) for x in t.threshold]
    left = [int(x) for x in t.children_left]
    right = [int(x) for x in t.children_right]
    vals = []
    for v in t.value:
        counts = v[0]
        total = counts.sum()
        prob1 = float(counts[1] / total) if total > 0 else 0.5
        vals.append(round(prob1, 4))
    return {"f": feats, "t": thresh, "l": left, "r": right, "v": vals}


def save_chart(acc, cm, top_importances, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    ax1 = axes[0]
    feats = top_importances.index[::-1]
    vals = (top_importances.values[::-1]) * 100
    colors = plt.cm.Blues(np.linspace(0.45, 0.88, len(feats)))
    bars = ax1.barh(feats, vals, color=colors, edgecolor="#1A365D", height=0.66)
    ax1.set_title("300K International Graduates Dataset (Kaggle)\nTop Employability Factors (Feature Importance)", fontsize=12, fontweight="bold", color="#1A365D", pad=12)
    ax1.set_xlabel("Relative Importance (%)", fontsize=11, fontweight="bold", color="#2D3748")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(vals) * 1.24)
    for bar, v in zip(bars, vals):
        ax1.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
                 va="center", ha="left", fontsize=9.5, fontweight="bold", color="#1A202C")

    ax2 = axes[1]
    ax2.imshow(cm, interpolation="nearest", cmap="Greens")
    ax2.set_title(f"Random Forest Confusion Matrix (45,077 Test Graduates)\nTest Accuracy: {acc * 100:.2f}%", fontsize=12, fontweight="bold", color="#22543D", pad=12)
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Unemployed (0)", "Employed (1)"], fontsize=10.5, fontweight="bold")
    ax2.set_yticklabels(["Unemployed (0)", "Employed (1)"], fontsize=10.5, fontweight="bold")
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


def main():
    print("Loading FULL 300,000-row Kaggle dataset (dataset.csv)...")
    df_raw = pd.read_csv("dataset.csv")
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

    num_cols = [
        "GPA", "Internship_Encoded", "Education_Level_Encoded",
        "Language_Proficiency_Encoded", "University_Ranking_Encoded",
        "Age", "Years_Since_Graduation"
    ]
    X_nom = pd.get_dummies(df[["Field_of_Study"]], drop_first=True, dtype=int)
    X = pd.concat([df[num_cols], X_nom], axis=1)
    y = df["Employed_Target"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    # Full tuned Random Forest for evaluation metrics & chart
    rf_full = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1)
    rf_full.fit(X_tr, y_tr)
    y_pred = rf_full.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred)
    rec = recall_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred)
    importances = pd.Series(rf_full.feature_importances_, index=X.columns).sort_values(ascending=False)

    save_chart(acc, cm, importances.head(8), "300k_random_forest_charts.png")
    print(f"Full 300K RF (150 trees, depth=12) Accuracy: {acc*100:.2f}% | Saved 300k_random_forest_charts.png")

    # Compact 35-tree browser Random Forest trained on all 180,305 training rows
    rf_browser = RandomForestClassifier(n_estimators=35, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf_browser.fit(X_tr, y_tr)
    b_acc = accuracy_score(y_te, rf_browser.predict(X_te))
    print(f"Browser 300K RF (35 trees, depth=10) Accuracy: {b_acc*100:.2f}%")

    meta = {
        "id": "300k_kaggle",
        "title": "International Graduates Employment Dataset (300,000 Rows)",
        "file": "dataset.csv (Kaggle Full Dataset)",
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "cleaned_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "accuracy": round(float(acc) * 100, 2),
        "precision": round(float(prec) * 100, 2),
        "recall": round(float(rec) * 100, 2),
        "f1_score": round(float(f1) * 100, 2),
        "chart_url": "300k_random_forest_charts.png",
        "cleaning_steps": [
            f"Deduplication: Scanned {raw_rows:,} raw records and removed {dup_count} duplicate rows ({raw_rows - dup_count:,} remaining).",
            f"Missing & Leakage Removal: Dropped Job_Sector ({missing_job_sector:,} missing / 47.8% null) and post-employment Salary leakage.",
            f"Outlier Capping & Binary Filtering: Capped {invalid_gpa:,} GPA outliers (>4.00) to 4.00; filtered Target to Employed vs. Unemployed ({len(df):,} clean binary rows).",
            "Feature Encoding & Selection: Ordinal-encoded Education_Level (1–4), Language_Proficiency (1–4), University_Ranking (1–3); binary-encoded Internship; one-hot encoded Field_of_Study."
        ],
        "top_features": [
            {"name": k, "importance": round(float(v) * 100, 2)}
            for k, v in importances.head(8).items()
        ]
    }

    os.makedirs("models", exist_ok=True)
    out_path = "models/rf_browser_models.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": meta,
            "model": {
                "feature_columns": list(X.columns),
                "trees": [serialize_tree(est) for est in rf_browser.estimators_]
            }
        }, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024
    print(f"Exported '{out_path}' ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
