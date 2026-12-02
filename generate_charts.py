"""
generate_charts.py
Generates presentation-ready PNG charts for both the 300,000-row dataset (dataset.csv)
and the 50,000-row dataset (student_career_success_dataset.csv):
  1. 300k_random_forest_charts.png (Feature Importance + Confusion Matrix)
  2. 50k_random_forest_charts.png  (Feature Importance + Confusion Matrix)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def plot_dashboard(title_prefix, acc, cm, class_names, top_importances, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # --- Panel 1: Top Feature Importances ---
    ax1 = axes[0]
    feats = top_importances.index[::-1]
    vals = (top_importances.values[::-1]) * 100
    colors = plt.cm.Blues(np.linspace(0.45, 0.88, len(feats)))
    bars = ax1.barh(feats, vals, color=colors, edgecolor="#1A365D", height=0.68)
    ax1.set_title(f"{title_prefix}\nTop Employability Factors (Feature Importance)", fontsize=12.5, fontweight="bold", color="#1A365D", pad=12)
    ax1.set_xlabel("Relative Importance (%)", fontsize=11, fontweight="bold", color="#2D3748")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(vals) * 1.22)
    for bar, v in zip(bars, vals):
        ax1.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
                 va="center", ha="left", fontsize=9.5, fontweight="bold", color="#1A202C")

    # --- Panel 2: Confusion Matrix Heatmap ---
    ax2 = axes[1]
    im = ax2.imshow(cm, interpolation="nearest", cmap="Greens")
    ax2.set_title(f"Random Forest Confusion Matrix\n(Test Accuracy: {acc * 100:.2f}%)", fontsize=12.5, fontweight="bold", color="#22543D", pad=12)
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
            label_type = "True Neg" if (i == 0 and j == 0) else ("True Pos" if (i == 1 and j == 1) else ("False Pos" if i == 0 else "False Neg"))
            ax2.text(
                j, i,
                f"{label_type}\n{cm[i, j]:,}\n({pct:.1f}%)",
                ha="center", va="center",
                fontsize=11, fontweight="bold",
                color="white" if cm[i, j] > thresh else "#1A202C"
            )

    plt.tight_layout(pad=2.5)
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart -> {out_png}")


def main():
    # 1. Generate charts for 300k dataset.csv
    df300 = pd.read_csv("cleaned_300k_graduates.csv")
    num_cols_300 = [
        "GPA", "Internship_Encoded", "Education_Level_Encoded",
        "Language_Proficiency_Encoded", "University_Ranking_Encoded",
        "Age", "Years_Since_Graduation"
    ]
    nom_cols_300 = ["Field_of_Study", "Visa_Type", "Gender", "Region_of_Study", "Country_of_Origin"]
    X300 = pd.concat([df300[num_cols_300], pd.get_dummies(df300[nom_cols_300], drop_first=True, dtype=int)], axis=1)
    y300 = df300["Employed_Target"]

    X_tr, X_te, y_tr, y_te = train_test_split(X300, y300, test_size=0.20, random_state=42, stratify=y300)
    rf300 = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_split=5, random_state=42, n_jobs=-1)
    rf300.fit(X_tr, y_tr)
    y_pred300 = rf300.predict(X_te)
    acc300 = accuracy_score(y_te, y_pred300)
    cm300 = confusion_matrix(y_te, y_pred300)
    imp300 = pd.Series(rf300.feature_importances_, index=X300.columns).sort_values(ascending=False).head(8)

    plot_dashboard(
        "300K International Graduates Dataset (dataset.csv)",
        acc300, cm300,
        ["Unemployed (0)", "Employed (1)"],
        imp300,
        "300k_random_forest_charts.png"
    )

    # 2. Generate charts for 50k student_career_success_dataset.csv
    df50 = pd.read_csv("cleaned_50k_career_success.csv")
    num_cols_50 = [
        "Age", "University_Year_Encoded", "Attendance_Percentage",
        "Study_Hours_Per_Week", "CGPA", "Academic_Performance_Encoded",
        "Programming_Skill", "Projects_Completed", "Certifications",
        "Hackathons", "GitHub_Profile_Encoded", "Internships",
        "Leadership_Experience_Encoded", "LinkedIn_Profile_Encoded",
        "Resume_Score", "Communication_Skills", "Teamwork",
        "Problem_Solving", "English_Proficiency_Encoded", "Interview_Score"
    ]
    X50 = pd.concat([df50[num_cols_50], pd.get_dummies(df50[["Major", "Gender"]], drop_first=True, dtype=int)], axis=1)
    y50 = df50["Placed_Target"]

    X_tr50, X_te50, y_tr50, y_te50 = train_test_split(X50, y50, test_size=0.20, random_state=42, stratify=y50)
    rf50 = RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_split=5, random_state=42, n_jobs=-1)
    rf50.fit(X_tr50, y_tr50)
    y_pred50 = rf50.predict(X_te50)
    acc50 = accuracy_score(y_te50, y_pred50)
    cm50 = confusion_matrix(y_te50, y_pred50)
    imp50 = pd.Series(rf50.feature_importances_, index=X50.columns).sort_values(ascending=False).head(10)

    plot_dashboard(
        "50K Student Career Success Dataset (student_career_success_dataset.csv)",
        acc50, cm50,
        ["Not Placed (0)", "Placed (1)"],
        imp50,
        "50k_random_forest_charts.png"
    )


if __name__ == "__main__":
    main()

