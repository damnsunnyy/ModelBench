from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from modelbench.data import DatasetError, dataset_profile, load_dataset, make_preprocessor
from modelbench.metrics import evaluate, primary_metric
from modelbench import engine


def write_csv(path: Path, frame: pd.DataFrame) -> Path:
    frame.to_csv(path, index=False)
    return path


def sample_frame(rows: int = 30) -> pd.DataFrame:
    return pd.DataFrame({
        "age": np.arange(rows, dtype=float),
        "city": ["Pune", "Delhi", "Mumbai"] * (rows // 3) + ["Pune"] * (rows % 3),
        "churned": [index % 2 for index in range(rows)],
    })


def test_load_dataset_removes_unlabelled_targets_and_tracks_count(tmp_path):
    frame = sample_frame()
    frame.loc[0, "churned"] = np.nan
    path = write_csv(tmp_path / "sample.csv", frame)

    features, target = load_dataset(path, "churned")

    assert len(features) == len(target) == 29
    assert target.attrs["missing_removed"] == 1
    assert "churned" not in features.columns


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(DatasetError, match="does not exist"):
        load_dataset(tmp_path / "missing.csv", "target")


def test_load_dataset_rejects_missing_target(tmp_path):
    path = write_csv(tmp_path / "sample.csv", sample_frame())
    with pytest.raises(DatasetError, match="Target column"):
        load_dataset(path, "unknown")


def test_load_dataset_rejects_too_few_labeled_rows(tmp_path):
    path = write_csv(tmp_path / "small.csv", sample_frame(10))
    with pytest.raises(DatasetError, match="At least 12"):
        load_dataset(path, "churned")


def test_load_dataset_rejects_single_class_target(tmp_path):
    frame = sample_frame()
    frame["churned"] = 1
    path = write_csv(tmp_path / "one-class.csv", frame)
    with pytest.raises(DatasetError, match="at least two distinct"):
        load_dataset(path, "churned")


def test_preprocessor_handles_unseen_categories():
    train = pd.DataFrame({"age": [20, 30, np.nan, 50], "city": ["Pune", "Delhi", "Pune", "Delhi"]})
    test = pd.DataFrame({"age": [40], "city": ["Nagpur"]})
    preprocessor = make_preprocessor(train)
    preprocessor.fit(train)

    transformed = preprocessor.transform(test)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] >= 3
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()


def test_dataset_profile_reports_missingness_and_feature_types():
    features = pd.DataFrame({"age": [20, np.nan], "city": ["Pune", None]})
    target = pd.Series([0, 1])
    profile = dataset_profile(features, target)

    assert profile["rows"] == 2
    assert profile["features"] == 2
    assert profile["numeric_features"] == 1
    assert profile["categorical_features"] == 1
    assert profile["missing_feature_cells"] == 2


def test_metrics_use_macro_f1_for_classification():
    result = evaluate("classification", [0, 0, 1, 1], [0, 1, 1, 1])

    assert result["accuracy"] == 0.75
    assert 0 <= result["f1_macro"] <= 1
    assert primary_metric("classification") == "f1_macro"


def test_metrics_report_regression_errors():
    result = evaluate("regression", [1.0, 2.0, 3.0], [1.0, 2.0, 4.0])

    assert result["mae"] == pytest.approx(1 / 3)
    assert result["rmse"] == pytest.approx((1 / 3) ** 0.5)
    assert primary_metric("regression") == "r2"


def test_classification_benchmark_returns_ranked_result(tmp_path, monkeypatch):
    path = write_csv(tmp_path / "classification.csv", sample_frame())
    monkeypatch.setattr(engine, "candidate_estimators", lambda task, seed: [
        ("majority baseline", DummyClassifier(strategy="most_frequent"))
    ])

    result = engine.run_benchmark(path, "churned", seed=7)

    assert result["best_model"] == "majority baseline"
    assert result["results"][0]["rank"] == 1
    assert result["confusion_matrix"] is not None
    assert result["profile"]["rows"] == 30


def test_regression_benchmark_rejects_non_numeric_target(tmp_path):
    frame = sample_frame()
    frame["churned"] = ["yes" if value else "no" for value in frame["churned"]]
    path = write_csv(tmp_path / "bad-regression.csv", frame)

    with pytest.raises(DatasetError, match="numeric values"):
        engine.run_benchmark(path, "churned", task="regression")


def test_benchmark_rejects_unknown_task(tmp_path):
    path = write_csv(tmp_path / "sample.csv", sample_frame())
    with pytest.raises(DatasetError, match="Task must be"):
        engine.run_benchmark(path, "churned", task="clustering")


def test_benchmark_rejects_invalid_holdout_fraction(tmp_path):
    path = write_csv(tmp_path / "sample.csv", sample_frame())
    for value in (0, 1, -0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(DatasetError, match="test_size"):
            engine.run_benchmark(path, "churned", test_size=value)


def test_benchmark_rejects_invalid_cross_validation_fold_count(tmp_path):
    path = write_csv(tmp_path / "sample.csv", sample_frame())
    for value in (-1, 1, 2.5, True):
        with pytest.raises(DatasetError, match="cv must be"):
            engine.run_benchmark(path, "churned", cv=value)


def test_benchmark_reports_class_distribution(tmp_path, monkeypatch):
    path = write_csv(tmp_path / "classification.csv", sample_frame())
    monkeypatch.setattr(engine, "candidate_estimators", lambda task, seed: [
        ("majority baseline", DummyClassifier(strategy="most_frequent"))
    ])
    result = engine.run_benchmark(path, "churned", seed=7)
    distribution = {item["label"]: item for item in result["class_distribution"]}
    assert distribution["0"]["count"] == 15
    assert distribution["1"]["count"] == 15
    assert distribution["0"]["fraction"] == pytest.approx(0.5)
