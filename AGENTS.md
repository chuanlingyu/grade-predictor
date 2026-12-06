# Repository Guidelines

## Project Structure & Module Organization

- `src/api/app.py` serves the Flask API. `src/models/` trains GPA models and combines predictions in `schedule_pipeline.py`. `src/data_processing/`, `src/features/`, and `src/utils/` handle cleaning, feature preparation, and course lookup.
- `frontend/src/` contains the React app. Put UI components in `components/`, API calls in `utils/api.js`, imported assets in `assets/`, and static files in `frontend/public/`.
- Keep source CSVs in `data/raw/` intact. Write derived datasets to `data/processed/` and trained artifacts to `outputs/models/`. Use `notebooks/exploration.ipynb` for exploratory analysis.

## Build, Test, and Development Commands

Run these commands from the repository root. Use a Python virtual environment for backend dependencies.

- `python -m pip install -r requirements.txt` and `npm run frontend:install` install backend and frontend dependencies, respectively.
- `python src/models/class_gpa.py` and `python src/models/student_gpa.py` generate the two model artifacts needed for local predictions.
- Run `npm run backend` to start Flask on port 5000 and `npm run dev` in a second terminal to start Vite. To override the prediction URL, copy `frontend/.env.example` to `frontend/.env` and set `VITE_PREDICT_URL`.
- `npm run lint` runs frontend ESLint. `npm run build` writes the production bundle to `frontend/dist/`, and `npm run preview` serves that bundle locally.

## Coding Style & Naming Conventions

Use four spaces and `snake_case` for Python functions and variables. Use two spaces, `PascalCase` component names and filenames (such as `CourseRow.jsx`), and `camelCase` helpers in JavaScript. Follow `frontend/eslint.config.js` for JavaScript and JSX.

## Testing Guidelines

Run the backend regression tests with `python -m unittest discover -s tests`. For user-facing changes, run lint and build, then validate a known course and submit a prediction in the UI. For model changes, rerun the affected trainer and record MAE, RMSE, and R².

## Commit & Pull Request Guidelines

Use short, descriptive commit subjects, following examples such as `Simplify main.py`. In pull requests, summarize the change, list verification steps and results, link related issues when available, and include screenshots for visible UI changes.
