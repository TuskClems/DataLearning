"""
export_browser_models.py
Exports compact, browser-executable Random Forest decision trees to
'models/rf_browser_models.json' so the Graduate Employability Prediction System
runs 100% client-side on GitHub Pages (no Python backend required!).
"""

import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def serialize_tree(tree):
    """Compact array representation of a scikit-learn DecisionTree."""
    t = tree.tree_
    feats = [int(f) for f in t.feature]
    thresh = [round(float(x), 4) for x in t.threshold]
    left = [int(x) for x in t.children_left]
    right = [int(x) for x in t.children_right]
    # Probability of class 1 (Employed) at each node
    vals = []
    for v in t.value:
        counts = v[0]
        total = counts.sum()
        prob1 = float(counts[1] / total) if total > 0 else 0.5
        vals.append(round(prob1, 4))
    return {"f": feats, "t": thresh, "l": left, "r": right, "v": vals}


def build_compact_50k_kaggle():
    df = pd.read_csv("graduates_50k_kaggle.csv").drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["Job_Sector", "Salary"])
    df = df[df["Employment_Status"].isin(["Employed", "Unemployed"])].copy().reset_index(drop=True)
    df["Employed_Target"] = (df["Employment_Status"] == "Employed").astype(int)
    df["GPA"] = df["GPA"].clip(0.0, 4.0)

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
    rf = RandomForestClassifier(n_estimators=35, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, rf.predict(X_te))
    print(f"Browser RF 50K Kaggle (35 trees, depth=8) Accuracy: {acc*100:.2f}%")
    return {
        "feature_columns": list(X.columns),
        "trees": [serialize_tree(est) for est in rf.estimators_]
    }


def build_compact_35k_uni():
    df = pd.read_csv("raw_graduate_data_35k.csv", keep_default_na=False, na_values=[""]).drop_duplicates().reset_index(drop=True)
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
    df.loc[(df["GPA"] < 1.0) | (df["GPA"] > 4.0), "GPA"] = np.nan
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

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=35, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, rf.predict(X_te))
    print(f"Browser RF 35K Uni (35 trees, depth=8) Accuracy: {acc*100:.2f}%")
    return {
        "feature_columns": list(X.columns),
        "trees": [serialize_tree(est) for est in rf.estimators_]
    }


def main():
    with open("models/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Convert chart_url to relative paths so they work on GitHub Pages (/DataLearning/50k_kaggle_rf_charts.png)
    meta["50k_kaggle"]["chart_url"] = "50k_kaggle_rf_charts.png"
    meta["35k_uni"]["chart_url"] = "35k_rf_charts.png"

    payload = {
        "metadata": meta,
        "models": {
            "50k_kaggle": build_compact_50k_kaggle(),
            "35k_uni": build_compact_35k_uni()
        }
    }
    out_path = "models/rf_browser_models.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    import os
    size_kb = os.path.getsize(out_path) / 1024
    print(f"Exported '{out_path}' ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
