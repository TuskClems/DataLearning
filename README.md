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

## External Dataset Source (Full 300,000-Row Kaggle Dataset)
- **Dataset:** [International Graduates Employment Dataset (Kaggle)](https://www.kaggle.com/datasets/quackquackrp/international-graduates-employment-dataset) *(Author: `quackquackrp`)*
- **Raw -> Cleaned Size:** **300,000** raw rows -> **225,382** cleaned binary rows (`180,305` Training / `45,077` Testing)
- **Random Forest Test Accuracy:** **90.48%**

### Data Cleaning Pipeline Included
1. **Deduplication** — Scanned 300,000 records and removed 3 duplicate rows.
2. **Missing Value & Leakage Removal** — Dropped `Job_Sector` (143,353 missing / 47.8% null) and post-employment `Salary` leakage.
3. **Outlier Capping & Target Standardization** — Capped 5,607 out-of-bounds GPAs (`> 4.00`) to `4.00` and filtered target outcomes to binary `Employed` (1) vs. `Unemployed` (0).
4. **Feature Encoding & Stratified Split** — Ordinal/binary/one-hot encoding followed by a stratified **80% Training / 20% Testing** split.

---

## Project Files
- `Graduate_Employability_Prediction.ipynb` — **Main All-in-One Jupyter Notebook** (Phases 1–4: Data Collection, Improved Data Cleaning, Random Forest Training/Evaluation at 90.48%, Feature Importance, Confusion Matrix, and Career Counseling Insights — all outputs & charts pre-rendered!).
- `index.html` — GitHub Pages dashboard running the trained Random Forest ensemble directly in the browser via `models/rf_browser_models.json` (includes Live Predictor, Data Cleaning & Analytics, and Documentation & Sources tabs).
- `kaggle_300k_graduates_rf.py` & `export_browser_models.py` — Full 300K Data Cleaning, Random Forest training, chart generation, and browser-model export scripts.
- `300k_random_forest_charts.png` — Feature Importance and Confusion Matrix evaluation chart (90.48% accuracy).
- `Graduate_Employability_System_Flowchart.drawio` — Draw.io System Flowcharts, Detailed Data Cleaning Pipeline, and IPO Conceptual Framework.
