"""
export_browser_models.py
Exports the trained Random Forest decision trees (from Kaggle's International Graduates
Employment Dataset — 50,000-row stratified sample) to 'models/rf_browser_models.json'
for 100% client-side execution on GitHub Pages.
"""

import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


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
    print(f"Browser RF 50K Kaggle (35 trees, depth=10) Accuracy: {acc*100:.2f}%")
    return {
        "feature_columns": list(X.columns),
        "trees": [serialize_tree(est) for est in rf.estimators_]
    }


def main():
    with open("models/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    kaggle_meta = meta["50k_kaggle"]
    kaggle_meta["chart_url"] = "50k_kaggle_rf_charts.png"

    payload = {
        "metadata": kaggle_meta,
        "model": build_compact_50k_kaggle()
    }
    out_path = "models/rf_browser_models.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024
    print(f"Exported '{out_path}' ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
