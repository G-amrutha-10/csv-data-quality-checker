# CSV Data Quality and Anomaly Checker

A simple data tool built with Python, pandas, scikit-learn and Streamlit. Upload any CSV file and it reports data quality problems, flags unusual rows with a machine learning model, and runs an optional reconciliation check.

## Features
- **Profiling:** row and column counts, missing values per column, exact duplicate rows
- **Column issues:** text columns that look numeric (for example a rating column containing "unknown"), and constant columns
- **Quality score:** a simple score out of 100 (average of completeness and uniqueness)
- **Anomaly detection:** Isolation Forest flags unusual rows across the numeric columns, with an adjustable share
- **Reconciliation check:** verifies that column A × column B = result column, for example quantity × unit price = amount, within a tolerance
- **Built-in sample file** with deliberate problems, so the app works without uploading anything

## How It Works
1. The CSV is read with pandas (UTF-8, with a latin-1 fallback).
2. pandas finds missing values, duplicate rows and column issues.
3. For anomaly detection, missing numeric values are filled with the column median and an Isolation Forest model scores every row. The most unusual rows are flagged.
4. The reconciliation check compares the product of two columns with a third and lists rows that differ by more than the tolerance.

## Run Locally
Requires Python 3.9 or newer.
```bash
pip install -r requirements.txt
streamlit run app.py
```
If `streamlit` is not recognised on Windows, use `python -m streamlit run app.py`.
Then open http://localhost:8501

## Deploy (Streamlit Community Cloud)
1. Push this project to a public GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** (or **New app**), choose the repository, set the branch to `main` and the main file path to `app.py`.
4. Click **Deploy**. The first build takes a few minutes.

## Limitations
- Isolation Forest always flags roughly the share you choose, so a flagged row is a row to review, not proof of an error.
- Anomaly detection uses only numeric columns.
- The quality score is a simple learning metric, not an industry standard.
- Uploaded files are processed in memory and are not saved, but do not upload confidential data to a public deployment.

## Possible Improvements
- Date format and range checks
- Per-column outlier rules (for example IQR)
- Download a report of the issues found
- Compare two files for reconciliation

## AI Disclosure
This project was developed with the help of an AI assistant (Claude). I reviewed the code, ran it and can explain each step.
