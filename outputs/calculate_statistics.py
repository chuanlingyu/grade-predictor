"""Evaluate saved artifacts on the splits configured in their training modules."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.models import class_gpa, student_gpa

results = []
for name, module in [('Class GPA', class_gpa), ('Student GPA', student_gpa)]:
    data = module.load_data(ROOT / module.DATA_PATH)
    artifact = joblib.load(ROOT / module.ARTIFACT_PATH)
    split_metadata = {}
    if module is class_gpa:
        X_train, X_test, y_train, y_test, history = module.prepare_split(data)
        if artifact.get('instructor_history') != history:
            raise ValueError('Retrain the Class GPA artifact with `python src/models/class_gpa.py`.')
        baseline = history['fallback']
        split_metadata = {
            'training_cutoff': history['training_cutoff'],
            'holdout_start': history['holdout_start'],
        }
    else:
        X_train, X_test, y_train, y_test = module.split_data(data)
        baseline = y_train.mean()
    assert list(X_test.columns) == artifact['feature_columns'], 'Feature mismatch'
    prediction = artifact['model'].predict(X_test)
    error = prediction - y_test.to_numpy()
    results.append(dict(
        name=name, model=type(artifact['model']).__name__,
        **split_metadata,
        train_rows=len(X_train), test_rows=len(X_test),
        mae=mean_absolute_error(y_test, prediction),
        rmse=float(np.sqrt(mean_squared_error(y_test, prediction))),
        r2=r2_score(y_test, prediction),
        within_025=float(np.mean(np.abs(error) <= .25)),
        within_050=float(np.mean(np.abs(error) <= .5)),
        baseline_mae=mean_absolute_error(y_test, np.full(len(y_test), baseline)),
        saved_metrics=artifact.get('metrics'),
    ))
report = {
    'method': 'Saved Class GPA artifact evaluated on later terms using frozen training history. '
              'Saved Student GPA artifact evaluated on its configured random 80/20 split.',
    'limitations': [
        'Class GPA holds out complete terms. The earliest term contributes to history only.',
        'Class GPA uses surnames to match instructors, so shared surnames can combine histories.',
        'These are component metrics, not validation of the combined schedule prediction.',
    ],
    'results': results,
}
text = json.dumps(report, indent=2)
print(text)
(ROOT / 'outputs/model_statistics.json').write_text(text + '\n', encoding='utf-8')
