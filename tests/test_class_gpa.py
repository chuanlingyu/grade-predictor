import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

from src.models import class_gpa
from src.models.class_gpa import split_data
from src.models.predict import predict_course
from src.utils.course_loader import course_dict


def section_rows():
    return pd.DataFrame({
        "Term_Order": [0, 0, 1, 1, 2, 2, 3, 3],
        "YearTerm": ["2024-sp"] * 2 + ["2024-su"] * 2 + ["2024-fa"] * 2 + ["2025-wi"] * 2,
        "Instructor": ["ARAI", "BAKER", "ARAI", "CHEN", "ARAI", "BAKER", "ARAI", "DIAZ"],
        "Number": [100] * 8,
        "College": ["Other"] * 8,
        "Average_GPA": [2.0, 4.0, 4.0, 2.0, 2.0, 4.0, 0.0, 0.0],
    })


class ClassGPATrainingTests(unittest.TestCase):
    def test_load_data_keeps_low_gpas_and_orders_terms_by_the_academic_calendar(self):
        rows = pd.DataFrame({grade: [0, 0, 0, 0] for grade in (
            "A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F",
        )})
        rows["A"] = [1, 0, 0, 0]
        rows["F"] = [0, 1, 1, 0]
        rows["Students"] = [1, 1, 1, 0]
        rows["YearTerm"] = ["2025-sp", "2025-wi", "2024-fa", "2025-sp"]
        rows["Primary Instructor"] = [" Arai, A ", None, "Chen, B", "Chen, B"]
        rows["Subject"] = "AAS"
        rows["Number"] = 100

        with TemporaryDirectory() as folder:
            path = Path(folder) / "grades.csv"
            rows.to_csv(path, index=False)
            prepared = class_gpa.load_data(path)

        self.assertEqual(len(prepared), 3)
        prepared = prepared.sort_values("Term_Order")
        self.assertEqual(prepared["YearTerm"].tolist(), ["2024-fa", "2025-wi", "2025-sp"])
        self.assertEqual(prepared["Average_GPA"].tolist(), [0.0, 0.0, 4.0])
        self.assertEqual(prepared["Instructor"].tolist(), ["CHEN", "", "ARAI"])

    def test_split_reserves_entire_latest_term_and_excludes_warmup_from_fitting(self):
        X_train, X_test, y_train, y_test = split_data(section_rows())

        self.assertEqual(list(X_train.index), [2, 3, 4, 5])
        self.assertEqual(list(X_test.index), [6, 7])
        self.assertEqual(list(X_train.index), list(y_train.index))
        self.assertEqual(list(X_test.index), list(y_test.index))

    def test_same_term_grades_cannot_change_features_and_new_names_use_prior_mean(self):
        rows = section_rows()
        X_train, _, _, _ = split_data(rows)
        self.assertEqual(X_train.loc[[2, 3], "Instructor_Avg_GPA"].tolist(), [2.0, 3.0])
        self.assertEqual(X_train.loc[[4, 5], "Instructor_Avg_GPA"].tolist(), [3.0, 4.0])

        rows.loc[2, "Average_GPA"] = 1.0
        changed, _, _, _ = split_data(rows)
        assert_frame_equal(X_train.loc[[2, 3]], changed.loc[[2, 3]])
        self.assertAlmostEqual(changed.loc[4, "Instructor_Avg_GPA"], 1.5)

    def test_holdout_grades_do_not_change_train_or_holdout_features(self):
        rows = section_rows()
        rows.loc[7, ["Term_Order", "YearTerm"]] = [4, "2025-sp"]
        X_train, X_test, _, y_test = split_data(rows)
        history = class_gpa.prepare_split(rows)[-1]
        self.assertAlmostEqual(X_test.loc[6, "Instructor_Avg_GPA"], 8 / 3)
        self.assertAlmostEqual(X_test.loc[7, "Instructor_Avg_GPA"], 3.0)

        rows.loc[6:7, "Average_GPA"] = [4.0, 3.75]
        changed_train, changed_test, _, changed_y = split_data(rows)
        self.assertNotEqual(y_test.tolist(), changed_y.tolist())
        assert_frame_equal(X_train, changed_train)
        assert_frame_equal(X_test, changed_test)

        changed_history = class_gpa.prepare_split(rows)[-1]
        self.assertEqual(history, changed_history)
        self.assertEqual(history["training_cutoff"], "2024-fa")
        self.assertNotIn("DIAZ", history["averages"])


class ClassGPAPredictionTests(unittest.TestCase):
    def setUp(self):
        feature = "Instructor_Avg_GPA"
        model = LinearRegression().fit(pd.DataFrame({feature: [0.0, 4.0]}), [0.0, 4.0])
        self.artifact = {
            "model": model,
            "feature_columns": [feature],
            "instructor_history": {
                "averages": {"ARAI": 3.75},
                "fallback": 2.5,
                "training_cutoff": "2024-fa",
            },
        }

    def test_course_prediction_uses_saved_history_instead_of_catalogue_averages(self):
        with patch.dict(course_dict[("AAS", "100", "ARAI")], Instructor_Avg_GPA=1.25, Average_GPA=1.0):
            self.assertAlmostEqual(predict_course("aas", 100, " Arai, A ", self.artifact), 3.75)
        for name in ("", "Unknown Instructor"):
            with self.subTest(name=name):
                self.assertAlmostEqual(predict_course("AAS", 100, name, self.artifact), 2.5)
        self.assertIsNone(predict_course("XXXX", 999, "ARAI", self.artifact))

    def test_legacy_artifact_requires_retraining(self):
        del self.artifact["instructor_history"]
        with self.assertRaisesRegex(ValueError, r"python src/models/class_gpa\.py"):
            predict_course("AAS", 100, "ARAI", self.artifact)
