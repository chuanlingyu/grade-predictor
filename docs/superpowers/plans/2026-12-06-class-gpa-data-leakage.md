# Class GPA Data Leakage Implementation Plan

## Findings

`src/data_processing/clean_UIUCdata.py` computes `Instructor_Avg_GPA` from every row, including the row being predicted. `src/models/class_gpa.py` then randomly splits the already enriched data. The cleaner also filters rows with GPA thresholds calculated across the full dataset, so the test sample is selected using grade outcomes. At inference, `src/utils/course_loader.py` gets its instructor feature from a separate full-history aggregate with different grouping rules.

The saved Class GPA report gives an MAE of about 0.159 and R² of about 0.676 on the affected split. Treat those scores as historical context. The raw CSV has 56 terms, which makes a chronological holdout possible.

## 1. Correct training and evaluation

- [x] Add a small `unittest` regression fixture in `tests/test_class_gpa.py` with repeated instructors, a new instructor, multiple rows in one term, and a later holdout. Changing one row’s GPA must leave its own feature and every feature in its term unchanged. Changing holdout GPAs must leave all feature matrices and stored history unchanged.
- [x] Update `src/data_processing/clean_UIUCdata.py` and `src/models/class_gpa.py` to prepare term-level records from `data/raw/uiuc-gpa-dataset.csv`. Keep the term and instructor identity until feature generation. Use the existing GPA formula, exclude unusable records, and remove the full-dataset GPA outlier filter from the training and evaluation path. Keep the documented training command usable.
- [x] Reserve the newest complete terms accounting for roughly 20% of eligible rows. Give each training row an instructor average from completed earlier terms, with the earlier-term global mean as fallback. Use the first term to initialize history. Freeze the history at the split so every holdout prediction uses data from training terms. Keep the Random Forest and compare it with a training-mean baseline on the same holdout.

## 2. Use the same features in local predictions

- [x] Save the instructor lookup, fallback mean, and training cutoff with the Class GPA artifact. Use the app’s existing instructor-name normalization in both paths. Surname-only input can combine instructors who share a surname.
- [x] Update `src/models/predict.py` and `src/utils/course_loader.py` so the model gets its instructor feature from the saved lookup. Keep course validation and API payloads compatible. Use the saved fallback for missing or unknown instructors and give a clear retraining instruction for an old artifact.
- [x] Check prediction inputs for a known course with a known instructor, the same course with a blank or unknown instructor, and an unknown course. Verify that the course database’s aggregate GPA values cannot replace the artifact’s feature values.

## 3. Retrain and verify

- [x] Run the regression tests and retrain the Class GPA artifact after approval. Re-run the local statistics report and record the cutoff, row counts, MAE, RMSE, R², and same-holdout baseline MAE. The new scores measure later-term performance. The prior scores used a different, contaminated split.
- [x] Smoke-test `GET /courses/validate` and `POST /predict` with the refreshed artifact. Scope the model changes to Class GPA.
