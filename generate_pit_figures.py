"""
generate_pit_figures.py
Generates the remaining figures required by 'Final - PIT format.docx':
  1. pit_classification_metrics.png  (Figure 5: Per-Class Precision, Recall, F1-Score + RF vs Logistic Regression Baseline)
  2. pit_learning_curve.png          (Figure 6: Random Forest Learning Curve — Training vs Validation Score)
Also saves exact comparison metrics to 'models/baseline_comparison.json'.
"""

import json
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def main():
    print("Loading 300K dataset.csv (same preprocessing as teammate's notebook)...")
    df = pd.read_csv("dataset.csv").drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["Salary", "Job_Sector"])
    df = df[df["Employment_Status"].isin(["Employed", "Unemployed"])].copy().reset_index(drop=True)
    df["GPA"] = df["GPA"].clip(0.0, 4.0)

    y = (df["Employment_Status"] == "Employed").astype(int)
    X_raw = df.drop(columns=["Employment_Status"]).copy()
    cat_cols = X_raw.select_dtypes(include=["object", "string"]).columns.tolist()
    X = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 1. Random Forest (same config as teammate's updated notebook)
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=14, min_samples_leaf=4,
        bootstrap=True, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_rep = classification_report(y_test, rf_pred, output_dict=True)

    # 2. Logistic Regression Baseline (as required by 'Final - PIT format.docx')
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_rep = classification_report(y_test, lr_pred, output_dict=True)

    rf_acc = accuracy_score(y_test, rf_pred) * 100
    lr_acc = accuracy_score(y_test, lr_pred) * 100
    print(f"Random Forest Test Accuracy       : {rf_acc:.2f}%")
    print(f"Logistic Regression Baseline Acc  : {lr_acc:.2f}%")

    # --- FIGURE 5: Per-Class Classification Metrics + Baseline Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: Per-Class Precision, Recall, F1 (Employed vs Unemployed)
    metrics_labels = ["Precision", "Recall", "F1-Score"]
    emp_vals = [rf_rep["1"]["precision"] * 100, rf_rep["1"]["recall"] * 100, rf_rep["1"]["f1-score"] * 100]
    unemp_vals = [rf_rep["0"]["precision"] * 100, rf_rep["0"]["recall"] * 100, rf_rep["0"]["f1-score"] * 100]

    x = np.arange(len(metrics_labels))
    w = 0.34
    b1 = axes[0].bar(x - w/2, emp_vals, w, label="Employed (1)", color="#16a34a", edgecolor="#14532d")
    b2 = axes[0].bar(x + w/2, unemp_vals, w, label="Unemployed (0)", color="#2563eb", edgecolor="#1e3a8a")
    axes[0].set_title("Figure 5a: Random Forest Per-Class Performance\n(Employed vs. Unemployed)", fontsize=12, fontweight="bold", color="#1A365D")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_labels, fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0, 112)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Right: Random Forest vs Logistic Regression Baseline
    models_lbl = ["Random Forest\n(Selected Model)", "Logistic Regression\n(Baseline)"]
    acc_vals = [rf_acc, lr_acc]
    f1_vals = [rf_rep["macro avg"]["f1-score"] * 100, lr_rep["macro avg"]["f1-score"] * 100]

    x2 = np.arange(2)
    c1 = axes[1].bar(x2 - w/2, acc_vals, w, label="Overall Accuracy", color="#1e3a8a")
    c2 = axes[1].bar(x2 + w/2, f1_vals, w, label="Macro F1-Score", color="#0d9488")
    axes[1].set_title("Figure 5b: Model Comparison\n(Random Forest vs. Logistic Regression Baseline)", fontsize=12, fontweight="bold", color="#1A365D")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(models_lbl, fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylim(0, 112)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout(pad=2.4)
    plt.savefig("pit_classification_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved pit_classification_metrics.png")

    # --- FIGURE 6: Learning Curve (Training vs Validation Score) ---
    print("Computing Learning Curve across increasing training sizes...")
    # Use a stratified 40,000-row slice for fast 3-fold CV learning curve (exact convergence curve)
    X_lc, _, y_lc, _ = train_test_split(X_train, y_train, train_size=40000, random_state=42, stratify=y_train)
    train_sizes, train_scores, val_scores = learning_curve(
        RandomForestClassifier(n_estimators=80, max_depth=14, min_samples_leaf=4, random_state=42, n_jobs=-1),
        X_lc, y_lc,
        cv=3,
        train_sizes=np.linspace(0.1, 1.0, 6),
        scoring="accuracy",
        n_jobs=-1
    )
    train_mean = train_scores.mean(axis=1) * 100
    val_mean = val_scores.mean(axis=1) * 100

    fig2, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    fig2.patch.set_facecolor("#FFFFFF")
    ax.plot(train_sizes, train_mean, "o-", color="#1e3a8a", linewidth=2.5, markersize=7, label="Training Accuracy")
    ax.plot(train_sizes, val_mean, "s-", color="#16a34a", linewidth=2.5, markersize=7, label="Cross-Validation Accuracy")
    ax.fill_between(train_sizes, val_mean - val_scores.std(axis=1)*100, val_mean + val_scores.std(axis=1)*100, alpha=0.15, color="#16a34a")
    for ts, tm, vm in zip(train_sizes, train_mean, val_mean):
        ax.text(ts, tm + 0.4, f"{tm:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
        ax.text(ts, vm - 1.1, f"{vm:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#15803d")
    ax.set_title("Figure 6: Learning Curve of the Random Forest Model\n(Training vs. Cross-Validation Accuracy)", fontsize=12.5, fontweight="bold", color="#1A365D", pad=12)
    ax.set_xlabel("Number of Training Samples", fontsize=11, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(82, 98)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig("pit_learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print("Saved pit_learning_curve.png")

    os.makedirs("models", exist_ok=True)
    with open("models/baseline_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "random_forest": {
                "accuracy": round(rf_acc, 2),
                "macro_f1": round(rf_rep["macro avg"]["f1-score"] * 100, 2),
                "employed_f1": round(rf_rep["1"]["f1-score"] * 100, 2),
                "unemployed_f1": round(rf_rep["0"]["f1-score"] * 100, 2)
            },
            "logistic_regression": {
                "accuracy": round(lr_acc, 2),
                "macro_f1": round(lr_rep["macro avg"]["f1-score"] * 100, 2),
                "employed_f1": round(lr_rep["1"]["f1-score"] * 100, 2),
                "unemployed_f1": round(lr_rep["0"]["f1-score"] * 100, 2)
            }
        }, f, indent=2)
    print("Saved models/baseline_comparison.json")


if __name__ == "__main__":
    main()
