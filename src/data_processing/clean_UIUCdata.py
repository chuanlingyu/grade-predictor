import pandas as pd

RAW_DATA_PATH = "data/raw/uiuc-gpa-dataset.csv"
TERM_ORDER = {"wi": 0, "sp": 1, "su": 2, "fa": 3}
GRADE_POINTS = {
    "A+": 4.0, "A": 4.0, "A-": 3.7,
    "B+": 3.3, "B": 3.0, "B-": 2.7,
    "C+": 2.3, "C": 2.0, "C-": 1.7,
    "D+": 1.3, "D": 1.0, "D-": 0.7, "F": 0.0,
}

college_map = {
    "Engineering": ["CS","ECE","ME","CEE","TAM","AE","MSE","BIOE","CHBE","IE","NPRE","SE"],
    "LAS": ["MATH","STAT","PHYS","CHEM","ECON","PSYC","SOC","HIST","ENGL","PHIL","ANTH","LING","GEOG","GEOL","ATMS","ASTR","MCB","EPS"],
    "Business": ["ACCY","BADM","FIN","BUS"],
    "ACES": ["ABE","ACES","ANSC","CPSC","NRES","HORT","NUTR","FSHN","ALEC","AGCM"],
    "FAA": ["ARCH","ART","ARTD","ARTE","ARTF","ARTH","ARTJ","ARTS","MUS","MUSC","THEA","DANC","LA"],
    "Media": ["ADV","JOUR","MDIA","CMN"],
    "Education": ["CI","EDUC","EPSY","SPED"],
    "Languages": ["SPAN","FR","GER","CHIN","JAPN","KOR","ITAL","ARAB","RUSS"]
}
COLLEGES = sorted([*college_map, "Other"])


def map_college(subject):
    subject = str(subject).strip().upper()

    for college, subjects in college_map.items():
        if subject in subjects:
            return college
    return "Other"


def normalize_instructor(name):
    return str(name or "").partition(",")[0].strip().upper()


def prepare_class_rows(raw):
    """Prepare independent section targets and keep their terms for feature generation."""
    year_term = raw["YearTerm"].astype("string").str.strip().str.lower()
    term_parts = year_term.str.extract(r"^(\d{4})-(wi|sp|su|fa)$")
    term_order = pd.to_numeric(term_parts[0]) * len(TERM_ORDER) + term_parts[1].map(TERM_ORDER)

    grade_counts = raw[list(GRADE_POINTS)].apply(pd.to_numeric, errors="coerce")
    total_points = grade_counts.mul(pd.Series(GRADE_POINTS)).sum(axis=1, min_count=len(GRADE_POINTS))
    students = pd.to_numeric(raw["Students"], errors="coerce")
    average_gpa = total_points.round(2).div(students.where(students.gt(0))).round(2)
    rows = pd.DataFrame({
        "YearTerm": year_term,
        "Term_Order": term_order,
        "Instructor": raw["Primary Instructor"].fillna("").map(normalize_instructor),
        "Number": pd.to_numeric(raw["Number"], errors="coerce"),
        "College": raw["Subject"].fillna("").map(map_college),
        "Average_GPA": average_gpa,
    })
    return rows.loc[average_gpa.between(0, 4)].dropna(subset=["Number", "Term_Order"])


if __name__ == "__main__":
    prepare_class_rows(pd.read_csv(RAW_DATA_PATH)).to_csv("data/processed/cleaned_grades.csv", index=False)
