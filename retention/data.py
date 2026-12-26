"""Load the UCI 'Predict Students' Dropout and Academic Success' dataset.

Source: UCI ML Repository id 697 (CC BY 4.0); Realinho, Vieira Martins, Machado & Baptista (2021),
a Portuguese polytechnic. 4,424 anonymised students, outcome recorded at the end of the normal
course duration.

Scope note. This project studies **cohorts, not individuals**: every result is reported for groups
of students (programs, Mapper nodes, deciles), and no per-student score is exported. The dataset's
demographic and socio-economic columns are used only to *describe* the groups a structural analysis
finds and to audit whether model error is spread evenly across them — never as inputs a program
would act on. See the "Ethics and scope" section of the README.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/data.csv")

# Course codes -> names, from the dataset documentation.
COURSES = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education", 9991: "Management (evening)",
}
# Science / technology / health programs: the analogue of Dr. Boyd's STEM-discipline focus.
STEM_COURSES = {33, 9003, 9085, 9119, 9130, 9500, 9556}

# Columns describing the student's background. Used for group description and fairness audits only.
CONTEXT_COLS = ["Gender", "Age at enrollment", "Scholarship holder", "Debtor", "Tuition fees up to date",
                "Displaced", "International", "Educational special needs", "Marital status",
                "Mother's qualification", "Father's qualification", "Mother's occupation",
                "Father's occupation", "Nacionality", "Application mode", "Application order"]

# What a program can actually observe and act on early: prior preparation and first-term engagement.
ACADEMIC_COLS = [
    "Previous qualification (grade)", "Admission grade",
    "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)", "Curricular units 1st sem (credited)",
]
SECOND_TERM_COLS = [
    "Curricular units 2nd sem (enrolled)", "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)", "Curricular units 2nd sem (credited)",
]


def load(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df["course_name"] = df.Course.map(COURSES)
    df["is_stem"] = df.Course.isin(STEM_COURSES)
    df["left"] = (df.Target == "Dropout").astype(int)        # 1 = left the program
    df["graduated"] = (df.Target == "Graduate").astype(int)
    # engagement ratios: what fraction of attempted work was passed in each term
    for t in ("1st", "2nd"):
        enr = df[f"Curricular units {t} sem (enrolled)"].to_numpy(dtype=float)
        safe = np.where(enr > 0, enr, np.nan)  # a student enrolled in nothing has no rate
        for src, name in ((f"Curricular units {t} sem (approved)", f"pass_rate_{t}"),
                          (f"Curricular units {t} sem (without evaluations)", f"no_eval_frac_{t}")):
            df[name] = np.nan_to_num(df[src].to_numpy(dtype=float) / safe, nan=0.0)
    df["grade_change"] = df["Curricular units 2nd sem (grade)"] - df["Curricular units 1st sem (grade)"]
    return df


def stem(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.is_stem].reset_index(drop=True)


def outcome_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-program outcome summary, the table a department would actually read."""
    g = df.groupby("course_name").agg(
        students=("left", "size"), left_pct=("left", "mean"), graduated_pct=("graduated", "mean"),
        median_admission=("Admission grade", "median"), median_pass_rate_1st=("pass_rate_1st", "median"),
        stem=("is_stem", "first"))
    g[["left_pct", "graduated_pct"]] *= 100
    return g.sort_values("left_pct", ascending=False).round(1)
