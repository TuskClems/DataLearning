# Graduate Employability Prediction System (Random Forest)

A machine learning binary classification system that predicts whether a graduate will be **Employed** or **Unemployed** based on academic performance (GPA), skills/language proficiency, internship experience, education level, and field of study — complete with a full **Data Cleaning & Preprocessing pipeline**, **Draw.io System Flowcharts**, and an interactive **GitHub Pages Web Dashboard**.

**Live GitHub Pages Demo:** https://tuskclems.github.io/DataLearning/

---

## Group Members
- Joshua Agusan
- Jolina Ramao
- Tristan Amiel Clemen
- Julianna Alasan
- Edzel Auditor

---

## External Dataset Source
- **Dataset:** [International Graduates Employment Dataset (Kaggle)](https://www.kaggle.com/datasets/quackquackrp/international-graduates-employment-dataset) *(Author: `quackquackrp`)*
- **File Used:** `graduates_50k_kaggle.csv` (Stratified 50,000-row sample -> 37,564 cleaned binary records)
- **Random Forest Test Accuracy:** **90.38%** *(90.14% in-browser)*

### Data Cleaning Pipeline Included
1. **Deduplication** — Scans and removes duplicate records.
2. **Missing Value & Leakage Removal** — Drops `Job_Sector` (23,893 missing / 47.8% null) and post-employment `Salary` leakage.
3. **Outlier Capping & Target Standardization** — Caps 1,134 out-of-bounds GPAs (`> 4.00`) to `4.00` and filters target outcomes to binary `Employed` (1) vs. `Unemployed` (0).
4. **Feature Encoding & Stratified Split** — Ordinal/binary/one-hot encoding followed by a stratified **80% Training / 20% Testing** split.

---

## Project Files
- `index.html` — GitHub Pages dashboard running the trained Random Forest ensemble directly in the browser via `models/rf_browser_models.json` (includes Live Predictor, Data Cleaning & Analytics, and Documentation & Sources tabs).
- `graduates_50k_kaggle.csv` — 50,000-row stratified Kaggle dataset sample.
- `kaggle_300k_graduates_rf.py` & `export_browser_models.py` — Data Cleaning, Random Forest training, and browser-model export scripts.
- `50k_kaggle_rf_charts.png` — Feature Importance and Confusion Matrix evaluation chart.
- `Graduate_Employability_System_Flowchart.drawio` — Draw.io System Flowcharts, Detailed Data Cleaning Pipeline, and IPO Conceptual Framework.
