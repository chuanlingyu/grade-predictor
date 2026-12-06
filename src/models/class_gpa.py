import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Support running the documented script directly from the repository root.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_processing.clean_UIUCdata import COLLEGES, RAW_DATA_PATH, prepare_class_rows

DATA_PATH = Path(RAW_DATA_PATH)
ARTIFACT_PATH = Path("outputs/models/class_gpa_model.joblib")


def load_data(path=DATA_PATH):
    return prepare_class_rows(pd.read_csv(path))


def build_features(rows, instructor_averages, fallback):
    colleges = pd.Series(pd.Categorical(rows["College"], categories=COLLEGES), index=rows.index)
    features = rows[["Number"]].copy()
    features["Instructor_Avg_GPA"] = rows["Instructor"].map(instructor_averages).fillna(fallback)
    return features.join(pd.get_dummies(colleges, prefix="College"))


def prepare_split(df, target_col="Average_GPA"):
    """Return model matrices, targets, and instructor history frozen before the holdout."""
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    rows = df.dropna(subset=[target_col]).sort_values("Term_Order", kind="stable")
    term_counts = rows.groupby("Term_Order").size()
    if len(term_counts) < 3:
        raise ValueError("Class GPA training requires at least three terms of data.")

    # Reserve complete terms and leave at least a warm-up term and a fitting term.
    holdout_counts = term_counts.iloc[2:][::-1].cumsum()
    holdout_offset = min(holdout_counts.searchsorted(len(rows) * 0.2), len(holdout_counts) - 1)
    holdout_start = holdout_counts.index[holdout_offset]
    train = rows.loc[rows["Term_Order"] < holdout_start]
    test = rows.loc[rows["Term_Order"] >= holdout_start]

    instructor_totals = pd.DataFrame(columns=["sum", "count"], dtype=float)
    prior_sum = 0.0
    prior_count = 0
    training_features = []
    for _, term in train.groupby("Term_Order", sort=True):
        if prior_count:
            averages = instructor_totals["sum"] / instructor_totals["count"]
            training_features.append(build_features(term, averages, prior_sum / prior_count))

        named_sections = term.loc[term["Instructor"].ne("")]
        term_totals = named_sections.groupby("Instructor")[target_col].agg(["sum", "count"])
        instructor_totals = instructor_totals.add(term_totals, fill_value=0)
        prior_sum += term[target_col].sum()
        prior_count += len(term)

    averages = instructor_totals["sum"] / instructor_totals["count"]
    fallback = float(prior_sum / prior_count)
    history = {
        "averages": averages.to_dict(),
        "fallback": fallback,
        "training_cutoff": train["YearTerm"].iloc[-1],
        "holdout_start": test["YearTerm"].iloc[0],
    }
    X_train = pd.concat(training_features)
    X_test = build_features(test, averages, fallback)
    y_train = train.loc[train["Term_Order"] > train["Term_Order"].iloc[0], target_col]
    return X_train, X_test, y_train, test[target_col], history


def split_data(df, target_col="Average_GPA"):
    X_train, X_test, y_train, y_test, _ = prepare_split(df, target_col)
    return X_train, X_test, y_train, y_test


def train_class_gpa_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test, name="Model"):
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print(f"\n{name} Results:")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    return float(mae), float(rmse), float(r2)


def save_artifact(model, feature_columns, metrics, instructor_history, path=ARTIFACT_PATH):
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "instructor_history": instructor_history,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged_path = Path(folder) / path.name
        joblib.dump(artifact, staged_path)
        staged_path.replace(path)
    return path


def main():
    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test, history = prepare_split(df)
    print(f"Training through {history['training_cutoff']}: {len(y_train)} fitting rows")
    print(f"Held out from {history['holdout_start']}: {len(y_test)} rows")

    rf_model = train_class_gpa_model(X_train, y_train)
    mae, rmse, r2 = evaluate(rf_model, X_test, y_test, name="Random Forest")
    baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), history["fallback"]))
    print("Training-mean baseline MAE:", baseline_mae)

    save_path = save_artifact(
        rf_model,
        X_train.columns.tolist(),
        {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "baseline_mae": float(baseline_mae),
        },
        history,
    )
    print(f"Saved class GPA model artifact to {save_path}")


if __name__ == "__main__":
    main()

