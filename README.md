# Energy Report Generator

A Streamlit web application for exploring energy-consumption datasets with deterministic linear regression. Select numeric features and targets, inspect performance and relationships, then download a text report and prediction charts.

## Live application

Try the deployed app: [aireportgenereator.streamlit.app](https://aireportgenereator.streamlit.app/)

## Features

- Use the bundled Spanish electricity-generation sample dataset or upload your own CSV.
- Analyze one or multiple target columns with a reproducible 80/20 train/test split (`random_state=42`).
- Review MAE, RMSE, R², MAPE, actual-versus-predicted charts, feature correlations, and linear-model coefficients.
- Download an analysis report and PNG prediction charts directly from the browser.
- Keep uploaded data in the current Streamlit session; the app does not save it to a local Documents folder.

## Default sample analysis

The bundled `energy_data.csv` opens ready to analyze `total load actual` using these features:

- `generation fossil gas`
- `generation wind onshore`
- `forecast solar day ahead`
- `forecast wind onshore eday ahead`
- `total load forecast`

Choose **Run analysis** to generate the dashboard, or change the selected fields first.

## Run locally

Requirements: Python 3.10 or newer.

```bash
git clone https://github.com/vikas-00-cmd/Report_Generator.git
cd Report_Generator
python -m venv .venv
```

Activate the virtual environment, then install and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Commit and push `app.py`, `analysis.py`, `requirements.txt`, `energy_data.csv`, and this README to the public GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
3. Select **Create app**, choose `vikas-00-cmd/Report_Generator`, branch `main`, and set the main file path to `app.py`.
4. Select **Deploy**. Community Cloud will install the dependencies from `requirements.txt` and start the application.
5. The current public deployment is available at [aireportgenereator.streamlit.app](https://aireportgenereator.streamlit.app/). Future pushes to the selected branch redeploy the app automatically.

No secrets or external services are required.

## CSV requirements

- The first row must contain column names and the file must contain data rows.
- Select at least one feature and one target; a column cannot serve both roles.
- Selected columns must be numeric, fully numeric text, or consistently parseable dates. Text categories are not encoded automatically.
- Rows with missing values in selected fields are excluded. At least five complete rows must remain.

## Project structure

```text
app.py                 Streamlit interface and downloads
analysis.py            Data preparation, regression, metrics, charts, and report generation
energy_data.csv        Bundled sample dataset
requirements.txt       Community Cloud and local dependencies
tests/test_analysis.py Unit tests for analysis behavior
```

## Limitations

This application is intended for exploratory analysis and education. Linear regression only describes linear patterns in the selected historical data; it is not an operational forecasting or energy-management system. Validate results with domain expertise before making financial, safety, or operational decisions.
