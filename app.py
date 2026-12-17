"""CSV Data Quality and Anomaly Checker: a simple data tool built with Streamlit.

Upload any CSV file and the app will:
1. Profile it: missing values, duplicate rows, text columns that look numeric.
2. Flag unusual rows with Isolation Forest (an anomaly detection model from scikit-learn).
3. Run an optional reconciliation check, for example quantity x unit_price = amount.
"""

import io

import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="CSV Data Quality Checker", page_icon="🧹")

# Built-in sample file with deliberate problems:
# missing values (rows 17, 18, 19), a repeated row (row 26), a wrong amount (row 20),
# a text value in the numeric rating column (row 12), an extreme order (row 23)
# and a negative quantity (row 24).
SAMPLE_CSV = """order_id,customer,region,quantity,unit_price,amount,order_date,rating
ORD-1001,Asha,South,2,450,900,2026-01-03,5
ORD-1002,Ravi,North,1,1200,1200,2026-01-04,4
ORD-1003,Meena,East,3,300,900,2026-01-05,4
ORD-1004,Karthik,West,5,150,750,2026-01-06,3
ORD-1005,Divya,South,2,800,1600,2026-01-07,5
ORD-1006,Arjun,North,4,250,1000,2026-01-08,4
ORD-1007,Sneha,East,1,2200,2200,2026-01-09,5
ORD-1008,Vikram,West,3,400,1200,2026-01-10,3
ORD-1009,Lakshmi,South,2,650,1300,2026-01-11,4
ORD-1010,Naveen,North,6,100,600,2026-01-12,4
ORD-1011,Pooja,East,2,950,1900,2026-01-13,5
ORD-1012,Suresh,West,1,1500,1500,2026-01-14,unknown
ORD-1013,Anita,South,3,500,1500,2026-01-15,4
ORD-1014,Rahul,North,2,700,1400,2026-01-16,3
ORD-1015,Kavya,East,4,350,1400,2026-01-17,4
ORD-1016,Manoj,West,2,900,1800,2026-01-18,5
ORD-1017,Deepa,,3,420,1260,2026-01-19,4
ORD-1018,,South,1,1100,1100,2026-01-20,3
ORD-1019,Harish,North,,600,1200,2026-01-21,4
ORD-1020,Isha,East,2,800,1700,2026-01-22,5
ORD-1021,Gopal,West,3,330,990,2026-01-23,4
ORD-1022,Nisha,South,2,480,960,2026-01-24,4
ORD-1023,Tarun,North,500,150,75000,2026-01-25,3
ORD-1024,Uma,East,-2,700,-1400,2026-01-26,2
ORD-1025,Varun,West,2,1000,2000,2026-01-27,5
ORD-1003,Meena,East,3,300,900,2026-01-05,4"""


# ---------- Check functions ----------
def load_csv(file):
    """Read a CSV file. Falls back to latin-1 if the file is not UTF-8."""
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")


def missing_report(df):
    """Columns that have missing values, with count and percentage."""
    missing = df.isna().sum()
    report = pd.DataFrame({
        "column": missing.index,
        "missing_count": missing.values,
        "missing_percent": (missing.values / len(df) * 100).round(1),
    })
    return report[report["missing_count"] > 0].reset_index(drop=True)


def duplicate_rows(df):
    """Rows that repeat an earlier row exactly, with their row number."""
    repeated = df[df.duplicated(keep="first")].copy()
    repeated.insert(0, "row_number", repeated.index + 1)
    return repeated


def text_columns_that_look_numeric(df):
    """Text columns where most (80% or more) but not all values are numbers."""
    found = []
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        values = df[column].dropna()
        if len(values) == 0:
            continue
        share = pd.to_numeric(values, errors="coerce").notna().mean()
        if 0.8 <= share < 1:
            found.append({"column": column, "numeric_share": f"{share * 100:.0f}%"})
    return pd.DataFrame(found)


def constant_columns(df):
    """Columns that contain at most one distinct value."""
    return [column for column in df.columns if df[column].nunique(dropna=True) <= 1]


def quality_score(df):
    """Simple score: the average of completeness and uniqueness, out of 100."""
    total_cells = df.shape[0] * df.shape[1]
    completeness = 1 - df.isna().sum().sum() / total_cells
    uniqueness = 1 - df.duplicated().sum() / len(df)
    return round((completeness + uniqueness) / 2 * 100)


def find_anomalies(df, contamination):
    """Flag unusual rows with Isolation Forest on the numeric columns.

    Returns None if there are no numeric columns to analyse.
    """
    numeric = df.select_dtypes(include="number").dropna(axis=1, how="all")
    if numeric.shape[1] == 0:
        return None

    data = numeric.fillna(numeric.median())  # the model cannot handle missing values
    model = IsolationForest(contamination=contamination, random_state=42)
    labels = model.fit_predict(data)  # -1 means anomaly
    scores = model.decision_function(data)  # lower means more unusual

    flagged = df[labels == -1].copy()
    flagged.insert(0, "row_number", flagged.index + 1)
    flagged["anomaly_score"] = scores[labels == -1].round(3)
    return flagged.sort_values("anomaly_score")


def reconciliation_mismatches(df, column_a, column_b, column_result, tolerance):
    """Rows where column_a x column_b does not equal column_result (within a tolerance).

    Rows with missing values in these columns are skipped.
    """
    difference = (df[column_a] * df[column_b] - df[column_result]).abs()
    mismatched = df[difference > tolerance].copy()
    mismatched.insert(0, "row_number", mismatched.index + 1)
    mismatched["difference"] = difference[difference > tolerance].round(2)
    return mismatched


# ---------- Page ----------
def run_checks(df):
    # Overview
    st.subheader("Overview")
    st.dataframe(df.head(10))
    duplicates = duplicate_rows(df)
    missing_cells = int(df.isna().sum().sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", len(df))
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing cells", missing_cells)
    col4.metric("Duplicate rows", len(duplicates))

    st.metric("Quality score", f"{quality_score(df)} / 100")
    st.caption("Score = average of completeness (share of cells filled) and uniqueness (share of non-repeated rows).")

    # Missing values
    st.subheader("Missing values")
    missing = missing_report(df)
    if missing.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(missing)

    # Duplicates
    st.subheader("Duplicate rows")
    if duplicates.empty:
        st.success("No duplicate rows found.")
    else:
        st.warning(f"{len(duplicates)} row(s) repeat an earlier row exactly.")
        st.dataframe(duplicates)

    # Column issues
    st.subheader("Column issues")
    text_numbers = text_columns_that_look_numeric(df)
    constants = constant_columns(df)
    if text_numbers.empty and not constants:
        st.success("No column issues found.")
    if not text_numbers.empty:
        st.warning("These text columns look numeric but contain some non-numeric values:")
        st.dataframe(text_numbers)
    if constants:
        st.warning("Columns with only one distinct value: " + ", ".join(constants))

    # Anomaly detection
    st.subheader("Unusual rows (Isolation Forest)")
    contamination = st.slider(
        "Share of rows to flag as unusual", min_value=0.01, max_value=0.20, value=0.05, step=0.01
    )
    if len(df) < 10:
        st.info("At least 10 rows are needed for anomaly detection.")
    else:
        anomalies = find_anomalies(df, contamination)
        if anomalies is None:
            st.info("No numeric columns found, so anomaly detection was skipped.")
        else:
            st.write(f"{len(anomalies)} row(s) flagged. A lower anomaly score means a more unusual row.")
            st.dataframe(anomalies)

    # Reconciliation
    with st.expander("Reconciliation check (optional)"):
        numeric_columns = list(df.select_dtypes(include="number").columns)
        if len(numeric_columns) < 3:
            st.info("This check needs at least 3 numeric columns.")
        else:
            st.write("Check that column A × column B equals the result column.")
            column_a = st.selectbox("Column A", numeric_columns, index=0)
            column_b = st.selectbox("Column B", numeric_columns, index=1)
            column_result = st.selectbox("Result column", numeric_columns, index=2)
            tolerance = st.number_input("Allowed difference", min_value=0.0, value=0.01, step=0.01)
            mismatched = reconciliation_mismatches(df, column_a, column_b, column_result, tolerance)
            if mismatched.empty:
                st.success("All rows reconcile (rows with missing values are skipped).")
            else:
                st.warning(f"{len(mismatched)} row(s) do not reconcile.")
                st.dataframe(mismatched)


st.title("🧹 CSV Data Quality & Anomaly Checker")
st.write("Upload a CSV file to check its quality. Without an upload, a built-in sample file is used.")

uploaded_file = st.file_uploader("Upload a CSV file", type="csv")
if uploaded_file is None:
    st.info("Showing a built-in sample sales file that contains deliberate data problems.")
    source = io.StringIO(SAMPLE_CSV)
else:
    source = uploaded_file

data = None
try:
    data = load_csv(source)
except Exception as error:
    st.error(f"Could not read this file as a CSV: {error}")

if data is not None:
    if len(data) == 0 or data.shape[1] == 0:
        st.warning("The file has no data rows.")
    else:
        run_checks(data)

with st.expander("About this project"):
    st.write(
        "Missing values, duplicates and column issues are found with pandas. Unusual rows are flagged "
        "by Isolation Forest (scikit-learn), which isolates rows that differ from the rest across all "
        "numeric columns. It always flags roughly the share you choose, so a flagged row is a row to "
        "review, not proof of an error. The quality score is a simple learning metric. "
        "This tool does not change or save your data."
    )
