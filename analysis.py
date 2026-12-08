"""Reusable analysis functions for the Energy Report Streamlit application."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor


class AnalysisError(ValueError):
    """Raised when a dataset cannot be used for regression."""


@dataclass
class AnalysisResult:
    features: list[str]
    targets: list[str]
    cleaned_data: pd.DataFrame
    original_rows: int
    model: LinearRegression | MultiOutputRegressor
    x_test: pd.DataFrame
    y_test: pd.DataFrame
    predictions: np.ndarray
    metrics: pd.DataFrame
    correlations: pd.DataFrame
    coefficients: pd.DataFrame
    mean_prediction: pd.Series


def numeric_column_names(data: pd.DataFrame) -> list[str]:
    """Return columns that are already numeric or fully coercible to numbers/dates."""
    numeric: list[str] = []
    for name in data.columns:
        try:
            coerce_to_numeric(data[name], name)
            numeric.append(name)
        except AnalysisError:
            continue
    return numeric


def coerce_to_numeric(series: pd.Series, label: str) -> pd.Series:
    """Convert numeric or consistently date/numeric-text data to a numeric series."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(series):
        dates = pd.to_datetime(series, errors="coerce", utc=True)
        return dates.dt.tz_localize(None).astype("int64") / 1_000_000_000

    non_null = series.dropna()
    if non_null.empty:
        raise AnalysisError(f"Column '{label}' contains no usable values.")

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == non_null.shape[0]:
        return numeric

    dates = pd.to_datetime(series, errors="coerce", utc=True)
    if dates.notna().sum() == non_null.shape[0]:
        return dates.dt.tz_localize(None).astype("int64") / 1_000_000_000

    raise AnalysisError(
        f"Column '{label}' contains non-numeric values. Select a numeric column or preprocess the data."
    )


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    nonzero = np.abs(actual) > 1e-12
    if not nonzero.any():
        return float("nan")
    return float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)


def run_analysis(data: pd.DataFrame, features: Iterable[str], targets: Iterable[str]) -> AnalysisResult:
    """Clean selected columns, fit deterministic linear regression, and calculate outputs."""
    feature_names = list(features)
    target_names = list(targets)
    if not feature_names:
        raise AnalysisError("Select at least one feature column.")
    if not target_names:
        raise AnalysisError("Select at least one target column.")
    overlap = set(feature_names) & set(target_names)
    if overlap:
        raise AnalysisError(f"A column cannot be both a feature and target: {', '.join(sorted(overlap))}.")

    missing = set(feature_names + target_names) - set(data.columns)
    if missing:
        raise AnalysisError(f"Selected columns are not in the dataset: {', '.join(sorted(missing))}.")

    converted = pd.DataFrame(index=data.index)
    for name in feature_names + target_names:
        converted[name] = coerce_to_numeric(data[name], name)
    cleaned = converted.dropna()
    if len(cleaned) < 5:
        raise AnalysisError("At least 5 complete rows are required after removing missing values.")

    x = cleaned[feature_names]
    y = cleaned[target_names]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    if len(x_train) < 2 or len(x_test) < 1:
        raise AnalysisError("The selected data does not contain enough rows for train/test analysis.")

    model: LinearRegression | MultiOutputRegressor
    model = LinearRegression() if len(target_names) == 1 else MultiOutputRegressor(LinearRegression())
    model.fit(x_train, y_train)
    raw_predictions = model.predict(x_test)
    predictions = np.asarray(raw_predictions).reshape(-1, 1) if len(target_names) == 1 else np.asarray(raw_predictions)

    metric_rows = []
    coefficient_rows = []
    for index, target in enumerate(target_names):
        actual = y_test.iloc[:, index].to_numpy()
        predicted = predictions[:, index]
        metric_rows.append(
            {
                "target": target,
                "MAE": mean_absolute_error(actual, predicted),
                "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
                "R²": r2_score(actual, predicted),
                "MAPE (%)": _mape(actual, predicted),
            }
        )
        estimator = model if len(target_names) == 1 else model.estimators_[index]
        coefficient_rows.append(pd.Series(np.asarray(estimator.coef_).reshape(-1), index=feature_names, name=target))

    correlations = pd.DataFrame(
        {target: x.corrwith(y[target]) for target in target_names}
    )
    coefficients = pd.DataFrame(coefficient_rows)
    mean_values = x.mean().to_frame().T
    mean_raw = model.predict(mean_values)
    mean_values_predicted = np.asarray(mean_raw).reshape(-1) if len(target_names) == 1 else np.asarray(mean_raw)[0]

    return AnalysisResult(
        features=feature_names,
        targets=target_names,
        cleaned_data=cleaned,
        original_rows=len(data),
        model=model,
        x_test=x_test,
        y_test=y_test,
        predictions=predictions,
        metrics=pd.DataFrame(metric_rows).set_index("target"),
        correlations=correlations,
        coefficients=coefficients,
        mean_prediction=pd.Series(mean_values_predicted, index=target_names, name="Prediction at mean feature values"),
    )


def build_prediction_figure(result: AnalysisResult, target: str) -> plt.Figure:
    """Create one actual-versus-predicted chart for a selected target."""
    index = result.targets.index(target)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(result.y_test.iloc[:, index].to_numpy(), label="Actual", linewidth=2)
    axis.plot(result.predictions[:, index], label="Predicted", linewidth=2)
    axis.set_title(f"{target}: actual vs. predicted")
    axis.set_xlabel("Test-set sample")
    axis.set_ylabel(target)
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def figure_as_png(figure: plt.Figure) -> bytes:
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def _quality(r_squared: float) -> str:
    if r_squared >= 0.9:
        return "excellent"
    if r_squared >= 0.75:
        return "good"
    if r_squared >= 0.5:
        return "moderate"
    return "limited"


def build_report(result: AnalysisResult, source_name: str) -> str:
    """Build a portable plain-text report suitable for download."""
    lines = [
        "ENERGY REPORT",
        "=" * 60,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Data source: {source_name}",
        f"Rows analyzed: {len(result.cleaned_data)} of {result.original_rows}",
        f"Features: {', '.join(result.features)}",
        f"Targets: {', '.join(result.targets)}",
        "",
        "MODEL PERFORMANCE",
        "-" * 60,
    ]
    for target, metric in result.metrics.iterrows():
        mape = "not applicable" if pd.isna(metric["MAPE (%)"]) else f"{metric['MAPE (%)']:.2f}%"
        lines.extend(
            [
                f"{target}",
                f"  MAE: {metric['MAE']:.4f}",
                f"  RMSE: {metric['RMSE']:.4f}",
                f"  R²: {metric['R²']:.4f} ({_quality(metric['R²'])} fit)",
                f"  MAPE: {mape}",
                f"  Prediction at average feature values: {result.mean_prediction[target]:.4f}",
            ]
        )
    lines.extend(["", "TOP FEATURE RELATIONSHIPS", "-" * 60])
    for target in result.targets:
        top = result.correlations[target].abs().sort_values(ascending=False).head(3).index
        values = "; ".join(f"{name} ({result.correlations.loc[name, target]:.3f})" for name in top)
        lines.append(f"{target}: {values}")
    lines.extend(
        [
            "",
            "RECOMMENDATIONS",
            "-" * 60,
            "Use the model as an exploratory indicator, not an operational forecast.",
            "Collect additional domain-relevant features and validate performance over time.",
            "Consider cross-validation or non-linear models if R² is limited.",
            "Improve efficiency through monitoring, maintenance, load balancing, and energy-efficient equipment.",
        ]
    )
    return "\n".join(lines) + "\n"
