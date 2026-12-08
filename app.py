"""Streamlit entrypoint for the Energy Report Generator."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from analysis import AnalysisError, build_prediction_figure, build_report, figure_as_png, numeric_column_names, run_analysis


ROOT = Path(__file__).resolve().parent
SAMPLE_PATH = ROOT / "energy_data.csv"
DEFAULT_FEATURES = [
    "generation fossil gas",
    "generation wind onshore",
    "forecast solar day ahead",
    "forecast wind onshore eday ahead",
    "total load forecast",
]
DEFAULT_TARGETS = ["total load actual"]

st.set_page_config(page_title="Energy Report Generator", page_icon="⚡", layout="wide")


@st.cache_data(show_spinner=False)
def load_csv(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(__import__("io").BytesIO(contents))


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def safe_defaults(options: list[str], defaults: list[str]) -> list[str]:
    return [item for item in defaults if item in options]


st.title("⚡ Energy Report Generator")
st.caption("Explore energy data with deterministic linear-regression analysis and downloadable reports.")

with st.sidebar:
    st.header("Data source")
    use_sample = st.toggle("Use bundled sample dataset", value=True)
    upload = None if use_sample else st.file_uploader("Upload a CSV", type=["csv"])
    st.caption("Only CSV files are accepted. Uploaded data is processed for this session only.")

try:
    if use_sample:
        data = load_sample()
        source_name = SAMPLE_PATH.name
    elif upload is None:
        st.info("Upload a CSV file or switch back to the bundled sample dataset.")
        st.stop()
    else:
        data = load_csv(upload.getvalue())
        source_name = upload.name
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
    st.error(f"The CSV could not be read: {error}")
    st.stop()

if data.empty or len(data.columns) == 0:
    st.error("The selected CSV must contain a header row and at least one data row.")
    st.stop()

numeric_options = numeric_column_names(data)
if len(numeric_options) < 2:
    st.error("This dataset needs at least two numeric or consistently parseable date columns.")
    st.stop()

st.subheader("Dataset")
left, right, third = st.columns(3)
left.metric("Rows", f"{len(data):,}")
right.metric("Columns", len(data.columns))
third.metric("Model-ready columns", len(numeric_options))
with st.expander("Preview data"):
    st.dataframe(data.head(20), width="stretch")

st.subheader("Configure analysis")
feature_defaults = safe_defaults(numeric_options, DEFAULT_FEATURES) if use_sample else []
target_defaults = safe_defaults(numeric_options, DEFAULT_TARGETS) if use_sample else []
features = st.multiselect("Feature columns", numeric_options, default=feature_defaults)
target_options = [name for name in numeric_options if name not in features]
targets = st.multiselect("Target columns", target_options, default=[name for name in target_defaults if name in target_options])

if not st.button("Run analysis", type="primary"):
    st.stop()

try:
    with st.spinner("Training regression model and building report..."):
        result = run_analysis(data, features, targets)
except AnalysisError as error:
    st.error(str(error))
    st.stop()
except Exception as error:  # Keep unexpected data failures understandable in the hosted app.
    st.error(f"Analysis could not be completed: {error}")
    st.stop()

st.success(f"Analysis complete: {len(result.cleaned_data):,} usable rows after removing missing selected values.")
st.subheader("Model performance")
st.dataframe(result.metrics.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R²": "{:.4f}", "MAPE (%)": "{:.2f}"}), width="stretch")

st.subheader("Prediction charts")
pngs: dict[str, bytes] = {}
for target in result.targets:
    figure = build_prediction_figure(result, target)
    st.pyplot(figure, width="stretch")
    pngs[target] = figure_as_png(figure)
    plt.close(figure)

first, second = st.columns(2)
with first:
    st.subheader("Feature correlations")
    st.dataframe(result.correlations.style.format("{:.3f}"), width="stretch")
with second:
    st.subheader("Linear coefficients")
    st.dataframe(result.coefficients.style.format("{:.4f}"), width="stretch")

st.subheader("Predictions at average feature values")
st.dataframe(result.mean_prediction.to_frame(), width="stretch")

st.subheader("Recommendations")
st.markdown(
    "- Treat these results as exploratory estimates rather than operating forecasts.\n"
    "- Add domain-relevant conditions and compare results over time to improve reliability.\n"
    "- Reduce energy waste through monitoring, maintenance, efficient equipment, and load balancing."
)

report = build_report(result, source_name)
download_left, download_right = st.columns(2)
with download_left:
    st.download_button("Download report (.txt)", report, file_name="energy_report.txt", mime="text/plain")
with download_right:
    for target, png in pngs.items():
        st.download_button(
            f"Download {target} chart (.png)", png, file_name=f"{target.replace(' ', '_')}_prediction.png", mime="image/png"
        )
