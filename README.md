# Graduate Employability Prediction System (Random Forest)

A machine learning classification system that predicts whether a university graduate will be **Employed** or **Unemployed** based on academic performance (GPA), skills, internship experience, and degree program — complete with a full **Data Cleaning & Preprocessing pipeline**, **Draw.io System Flowcharts**, and an interactive **Web Dashboard**.

**Live GitHub Pages Demo:** https://tuskclems.github.io/DataLearning/

---

## Group Members
- Joshua Agusan
- Jolina Ramao
- Tristan Amiel Clemen
- Julianna Alasan
- Edzel Auditor

---

## System Overview & Models (10k–50k Dataset Range)

| Model | Dataset File | Raw -> Cleaned Rows | Random Forest Test Accuracy |
| :--- | :--- | :---: | :---: |
| **50K Kaggle Sample** | `graduates_50k_kaggle.csv` | 50,000 -> 37,564 | **90.38%** *(90.14% in-browser)* |
| **35K University Graduates** | `raw_graduate_data_35k.csv` | 35,450 -> 34,880 | **92.45%** *(92.52% in-browser)* |

### Data Cleaning Pipeline Included
1. **Deduplication & PII/Leakage Removal** — Removes duplicate records, non-predictive identifiers (`Student_ID`, `Full_Name`), and post-employment leakage (`Salary`).
2. **Missing Value Treatment** — Drops high-null columns (`Job_Sector`: 47.8% null) and records missing the target label; imputes numerical/categorical nulls with Median/Mode.
3. **Outlier Handling & Text Standardization** — Caps out-of-bounds GPAs (`> 4.00`) and standardizes inconsistent degree/skill labels.
4. **Feature Encoding & Stratified Split** — Ordinal/binary/one-hot encoding followed by a stratified **80% Training / 20% Testing** split.

---

## Project Files
- `index.html` — Static GitHub Pages dashboard running the trained Random Forest ensemble directly in the browser via `models/rf_browser_models.json`.
- `app.py` & `ui/index.html` — Local Python web server (`python app.py` -> `http://127.0.0.1:8000`).
- `train_ui_models.py` — Trains the Random Forest models and generates evaluation charts (`50k_kaggle_rf_charts.png`, `35k_rf_charts.png`).
- `export_browser_models.py` — Exports the trained scikit-learn Random Forest decision trees to `models/rf_browser_models.json` for GitHub Pages.
- `Graduate_Employability_System_Flowchart.drawio` — 4-tab Draw.io diagram (System Flowcharts, Detailed Data Cleaning Pipeline, IPO Conceptual Framework).

---

## Running Locally
```powershell
pip install pandas scikit-learn matplotlib
python train_ui_models.py
python app.py
```
Then open **http://127.0.0.1:8000** in your browser.
