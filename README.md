# Heart Disease Prediction System
**Live Demo:** [heart-disease-predictor-dk.streamlit.app](https://heart-disease-predictor-dk.streamlit.app)
An end-to-end machine learning web application that predicts heart disease risk from clinical measurements, explains individual predictions using SHAP, and logs inference history to a local SQLite database.

## Project Architecture
- **Data Storage:** Raw UCI Heart Disease data (920 records across 4 clinical centers) ingested into SQLite (`heart.db`), with a separate `predictions` table logging live app inferences.
- **Preprocessing Pipeline:** Built with Scikit-Learn `ColumnTransformer` and `Pipeline` to prevent data leakage (median imputation + standard scaling for numeric features; most-frequent imputation + one-hot encoding for categorical features).
- **Model Selection & Tuning:** Evaluated Logistic Regression, Random Forest, and Gradient Boosting using 5-fold Stratified Cross-Validation. Tuned Gradient Boosting via `GridSearchCV` (`max_depth=2`, `n_estimators=50`, `subsample=0.8`), achieving **0.8815 CV ROC-AUC** and **0.93 Test ROC-AUC**.
- **Clinical Threshold Optimization:** Lowered the classification threshold from 0.50 to **0.35**, increasing test-set **Recall from 91.2% to 96.1%** while maintaining an F1-score of **0.871**.
- **Explainability:** Integrated SHAP (`TreeExplainer`) to surface global feature drivers and per-patient waterfall plots directly in the UI. SHAP analysis also uncovered a dataset encoding artifact where missing cholesterol values were recorded as `0`.

## Tech Stack
Python, Pandas, Scikit-Learn, SHAP, SQLite, Matplotlib, Streamlit, Joblib

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python load_data.py
python -m streamlit run app.py
```