import pandas as pd
import pytest

from analysis import AnalysisError, numeric_column_names, run_analysis


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "feature_a": range(1, 21),
            "feature_b": [value * 2 for value in range(1, 21)],
            "target_a": [value * 3 + 1 for value in range(1, 21)],
            "target_b": [value * 4 - 2 for value in range(1, 21)],
            "label": ["category"] * 20,
        }
    )


def test_runs_single_target_analysis(data):
    result = run_analysis(data, ["feature_a", "feature_b"], ["target_a"])
    assert list(result.metrics.index) == ["target_a"]
    assert result.metrics.loc["target_a", "R²"] > 0.99


def test_runs_multi_target_analysis(data):
    result = run_analysis(data, ["feature_a"], ["target_a", "target_b"])
    assert result.predictions.shape[1] == 2
    assert set(result.metrics.index) == {"target_a", "target_b"}


def test_rejects_overlapping_feature_and_target(data):
    with pytest.raises(AnalysisError, match="both a feature and target"):
        run_analysis(data, ["feature_a"], ["feature_a"])


def test_rejects_non_numeric_selected_column(data):
    with pytest.raises(AnalysisError, match="non-numeric"):
        run_analysis(data, ["label"], ["target_a"])


def test_rejects_too_few_complete_rows():
    data = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 3, 4, 5]})
    with pytest.raises(AnalysisError, match="At least 5"):
        run_analysis(data, ["x"], ["y"])


def test_numeric_column_names_excludes_text(data):
    data = pd.DataFrame({"number": [1, 2], "text": ["a", "b"]})
    assert numeric_column_names(data) == ["number"]
