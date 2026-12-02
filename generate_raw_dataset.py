"""
generate_raw_dataset.py
Generates a realistic 'raw_graduate_data.csv' dataset (525 rows) for the
Graduate Employability Prediction System, complete with real-world data quality
issues (duplicates, missing values, inconsistent text formatting, outliers, and PII columns)
so the Data Cleaning pipeline can be properly demonstrated.
"""

import csv
import random

random.seed(42)

FIRST_NAMES = [
    "Joshua", "Jolina", "Tristan", "Julianna", "Edzel", "Mark", "Camille",
    "Angela", "Christian", "Bea", "John", "Patricia", "Gabriel", "Sofia",
    "Miguel", "Katrina", "Rafael", "Alyssa", "Daniel", "Clarisse"
]
LAST_NAMES = [
    "Agusan", "Ramao", "Clemen", "Alasan", "Auditor", "Santos", "Reyes",
    "Cruz", "Bautista", "Ocampo", "Garcia", "Mendoza", "Torres", "Flores",
    "Villanueva", "Ramos", "Castillo", "Rivera", "Aquino", "Navarro"
]

# Intentional variations in spelling/casing to demonstrate Text Standardization in Data Cleaning
DEGREE_VARIANTS = {
    "BSIT": ["BSIT", "BSIT", "BSIT", "bsit", "B.S. in Information Technology", "BS Information Technology"],
    "BSCS": ["BSCS", "BSCS", "BSCS", "bscs", "BS Computer Science", "B.S. Computer Science"],
    "BSIS": ["BSIS", "BSIS", "bsis", "BS Information Systems"],
    "BSBA": ["BSBA", "BSBA", "bsba", "BS Business Administration"],
    "BSED": ["BSED", "BSED", "bsed", "BS Education"]
}

SKILL_LEVEL_VARIANTS = {
    "Beginner": ["Beginner", "beginner", "Basic"],
    "Intermediate": ["Intermediate", "intermediate", "Interm."],
    "Advanced": ["Advanced", "advanced", "Adv."]
}

INTERNSHIP_VARIANTS = {
    "Yes": ["Yes", "yes", "YES", "Completed"],
    "No": ["No", "no", "NO", "None"]
}


def generate_clean_record(idx: int) -> dict:
    student_id = f"2022-{10000 + idx}"
    full_name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    
    true_degree = random.choices(
        ["BSIT", "BSCS", "BSIS", "BSBA", "BSED"],
        weights=[0.30, 0.25, 0.15, 0.18, 0.12]
    )[0]
    degree_raw = random.choice(DEGREE_VARIANTS[true_degree])

    # Philippine University GPA scale: 1.00 (Highest) to 3.00 (Passing), or 4.0 scale.
    # Let's use a 1.00 - 4.00 Cumulative GPA scale (higher = better, e.g. 1.50 - 4.00)
    # so it's intuitive for anyone reading feature correlations.
    gpa = round(random.gauss(3.05, 0.45), 2)
    gpa = max(1.75, min(4.00, gpa))

    true_tech_skill = random.choices(
        ["Beginner", "Intermediate", "Advanced"],
        weights=[0.25, 0.50, 0.25]
    )[0]
    tech_skill_raw = random.choice(SKILL_LEVEL_VARIANTS[true_tech_skill])

    comm_score = round(random.gauss(78, 10), 1)
    comm_score = max(50.0, min(99.0, comm_score))

    true_internship = random.choices(["Yes", "No"], weights=[0.72, 0.28])[0]
    internship_raw = random.choice(INTERNSHIP_VARIANTS[true_internship])

    internship_hours = random.choice([300, 400, 486, 500, 600]) if true_internship == "Yes" else 0
    certifications = random.choices([0, 1, 2, 3, 4], weights=[0.35, 0.30, 0.20, 0.10, 0.05])[0]

    # Calculate employability score based on features + realistic noise
    score = 0.0
    score += (gpa - 2.0) * 1.4
    score += {"Beginner": -0.6, "Intermediate": 0.4, "Advanced": 1.3}[true_tech_skill]
    score += (comm_score - 70) * 0.04
    score += 1.2 if true_internship == "Yes" else -0.9
    score += certifications * 0.35
    score += {"BSCS": 0.3, "BSIT": 0.25, "BSIS": 0.2, "BSBA": 0.1, "BSED": 0.1}[true_degree]
    score += random.gauss(0, 0.65)

    employment_status = "Employed" if score >= 1.75 else "Unemployed"

    return {
        "Student_ID": student_id,
        "Full_Name": full_name,
        "Degree_Program": degree_raw,
        "GPA": gpa,
        "Technical_Skills_Level": tech_skill_raw,
        "Communication_Skills_Score": comm_score,
        "Internship_Completed": internship_raw,
        "Internship_Hours": internship_hours,
        "Certifications_Count": certifications,
        "Employment_Status": employment_status
    }


def main():
    records = [generate_clean_record(i) for i in range(1, 35001)]

    # 1. Inject Missing Values (Nulls / empty strings)
    for i in random.sample(range(len(records)), 850):
        records[i]["GPA"] = ""
    for i in random.sample(range(len(records)), 620):
        records[i]["Technical_Skills_Level"] = ""
    for i in random.sample(range(len(records)), 540):
        records[i]["Communication_Skills_Score"] = ""
    for i in random.sample(range(len(records)), 480):
        records[i]["Internship_Completed"] = ""
    # Missing target label (should be dropped during cleaning)
    for i in random.sample(range(len(records)), 120):
        records[i]["Employment_Status"] = ""

    # 2. Inject Outliers / Invalid GPA Entries (e.g., negative or > 4.00)
    outlier_indices = random.sample(range(len(records)), 180)
    for idx in outlier_indices[:90]:
        records[idx]["GPA"] = 9.50  # Impossible GPA > 4.0
    for idx in outlier_indices[90:]:
        records[idx]["GPA"] = -2.10  # Impossible negative GPA

    # 3. Inject Duplicate Rows (450 duplicate survey submissions)
    duplicates = [records[i].copy() for i in random.sample(range(len(records)), 450)]
    records.extend(duplicates)
    random.shuffle(records)

    output_path = "raw_graduate_data_35k.csv"
    fieldnames = [
        "Student_ID",
        "Full_Name",
        "Degree_Program",
        "GPA",
        "Technical_Skills_Level",
        "Communication_Skills_Score",
        "Internship_Completed",
        "Internship_Hours",
        "Certifications_Count",
        "Employment_Status"
    ]

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Successfully generated '{output_path}' with {len(records)} rows!")


if __name__ == "__main__":
    main()

