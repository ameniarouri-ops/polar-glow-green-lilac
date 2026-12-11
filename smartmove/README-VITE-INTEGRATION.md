# SmartMove Vite + FastAPI integration

The existing Streamlit dashboard remains available at `app/streamlit_app.py`.
The new React interface uses the same saved scikit-learn pipeline through FastAPI;
it does not retrain or duplicate the model.

## Start the Python API

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r smartmove/requirements.txt
python -m pip install -r smartmove/api-requirements.txt
cd smartmove
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

The API expects `models/best_model.joblib`, `models/best_model.json`, and
`results/smartmove_test_sample.csv`. Feature names are read from the model's
`feature_names_in_` when available, otherwise from the sample CSV header.

## Start the Vite interface

In a second terminal, from the repository root:

```powershell
npm install
npm run dev
```

Open the Vite preview shown by the development environment (normally
`http://localhost:8080`). To use a separately hosted API, set
`VITE_SMARTMOVE_API_URL` to its base URL before starting Vite.

## Keep the professor-required Streamlit app

From the `smartmove` directory, run:

```powershell
python -m streamlit run app/streamlit_app.py
```

The Streamlit and Vite interfaces both load the same `models/best_model.joblib`.
The Vite app provides dashboard, activity prediction from predefined windows,
CSV upload and validation, model comparison, and dataset information.

## Important input contract

CSV uploads must contain exactly 561 columns, with the exact UCI HAR engineered
feature names in the exact expected order. All values must be numeric and finite.
The current classifier consumes pre-engineered UCI HAR windows, not raw live
accelerometer or gyroscope streams. The Linear SVM exposes decision scores, not
calibrated class probabilities.
