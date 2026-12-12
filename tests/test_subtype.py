"""Synthetic fixtures only; these checks do not reproduce research metrics."""

import csv
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.impute import KNNImputer

from msc_breast_cancer import subtype as s


def fixture_inputs(n=40):
    # Invented participant identifiers; never copied from a research record.
    ids = [f"TCGA-ZZ-{i:04d}" for i in range(n)]
    rng = np.random.default_rng(13)
    matrix = pd.DataFrame(rng.uniform(0.1, 0.9, (5, n)),
                          index=[f"feature_{i}" for i in range(5)], columns=ids)
    clinical = pd.DataFrame({"PATIENT_ID": ids, "SUBTYPE": [s.LABELS[i % 4] for i in range(n)]})
    return matrix, clinical


def test_identifier_normalization_and_tissue_boundaries():
    base = "TCGA-ZZ-0000"
    assert s.participant_id(" " + base.lower() + "-01a ", require_primary=True) == base
    assert s.participant_id(base + "-01A-01D-0000-01", require_primary=True) == base
    for invalid in [None, "unmapped", base + "junk", base + "-01-extra"]:
        with pytest.raises(ValueError):
            s.participant_id(invalid)
    with pytest.raises(ValueError, match="primary"):
        s.participant_id(base + "-11", require_primary=True)


def test_alignment_uses_identifiers_and_fixed_labels_not_row_position():
    matrix, clinical = fixture_inputs()
    matrix["TCGA-ZZ-9999"] = 0.5
    clinical.loc[len(clinical)] = ["TCGA-ZZ-9999", "BRCA_Normal"]
    X, y, summary = s.align_inputs(matrix.iloc[:, ::-1], clinical.sample(frac=1, random_state=8))
    assert summary["aligned_participants"] == 40
    assert summary["normal_like_excluded"] == 1
    assert y.index.equals(X.index)
    for _, row in clinical.iloc[:40].iterrows():
        assert y.loc[row.PATIENT_ID] == s.LABEL_TO_INT[row.SUBTYPE]
        np.testing.assert_allclose(X.loc[row.PATIENT_ID], matrix[row.PATIENT_ID])


@pytest.mark.parametrize("case", ["unknown", "missing_label", "missing_sample", "duplicate_clinical",
                                  "duplicate_sample", "duplicate_feature", "out_of_range", "infinity"])
def test_ambiguous_or_invalid_inputs_fail(case):
    matrix, clinical = fixture_inputs()
    if case == "unknown": clinical.loc[0, "SUBTYPE"] = "HER2"
    if case == "missing_label": clinical.loc[0, "SUBTYPE"] = None
    if case == "missing_sample": matrix = matrix.iloc[:, 1:]
    if case == "duplicate_clinical": clinical = pd.concat([clinical, clinical.iloc[[0]]])
    if case == "duplicate_sample": matrix[matrix.columns[0] + "-01A"] = matrix.iloc[:, 0]
    if case == "duplicate_feature": matrix.index = ["same"] * 5
    if case == "out_of_range": matrix.iloc[0, 0] = 1.1
    if case == "infinity": matrix.iloc[0, 0] = np.inf
    with pytest.raises(ValueError): s.align_inputs(matrix, clinical)


def test_duplicate_csv_headers_rejected_before_pandas_mangles_them(tmp_path):
    matrix, clinical = fixture_inputs()
    clinical.to_csv(tmp_path / "clinical.csv", index=False)
    with (tmp_path / "matrix.csv").open("w", newline="") as h:
        csv.writer(h).writerows([["feature", matrix.columns[0], matrix.columns[0]], ["f", 0.2, 0.4]])
    with pytest.raises(ValueError, match="unique sample headers"):
        s.read_inputs(tmp_path / "matrix.csv", tmp_path / "clinical.csv")


def test_stratification_reproducibility_disjointness_and_order():
    matrix, clinical = fixture_inputs(100)
    X, y, _ = s.align_inputs(matrix, clinical)
    train, test = s.split_cohort(X, y)
    assert len(train) == 80 and len(test) == 20
    assert not set(X.index[train]) & set(X.index[test])
    assert y.iloc[test].value_counts().to_dict() == {i: 5 for i in range(4)}
    X2, y2, _ = s.align_inputs(matrix.iloc[:, ::-1], clinical.iloc[::-1])
    train2, test2 = s.split_cohort(X2, y2)
    assert X.index[train].tolist() == X2.index[train2].tolist()
    assert X.index[test].tolist() == X2.index[test2].tolist()
    with pytest.raises(ValueError, match="indices"):
        s.split_cohort(X, y.iloc[::-1])
    with pytest.raises(ValueError):
        s.split_cohort(*s.align_inputs(*fixture_inputs(12))[:2])


def test_each_cv_fold_fits_imputation_and_selection_only_on_training(monkeypatch):
    matrix, clinical = fixture_inputs(80)
    X, y, _ = s.align_inputs(matrix, clinical)
    X.iloc[:, 0] = np.arange(80) / 100  # Unique row marker, within beta bounds.
    train, test = s.split_cohort(X, y, cv_folds=3)
    X_train, y_train = X.iloc[train], y.iloc[train]
    imputation_fits, selection_fits = [], []
    original_fit = KNNImputer.fit
    def track_imputation(self, values, labels=None):
        imputation_fits.append(np.asarray(values).copy())
        return original_fit(self, values, labels)
    def track_mi(values, labels, **kwargs):
        selection_fits.append((np.asarray(values).copy(), np.asarray(labels).copy()))
        return np.arange(values.shape[1], dtype=float)
    monkeypatch.setattr(KNNImputer, "fit", track_imputation)
    monkeypatch.setattr(s, "mutual_info_classif", track_mi)
    search = s.fit_training(X_train, y_train, features=2, cv_folds=3,
                           estimator=DummyClassifier(), param_grid={"model__strategy": ["prior", "uniform"]})
    assert len(imputation_fits) == len(selection_fits) == 7  # 2 candidates * 3 folds + refit
    expected_markers = set(X_train.iloc[:, 0])
    test_markers = set(X.iloc[test, 0])
    for imputed, (selected, labels) in zip(imputation_fits, selection_fits):
        assert set(imputed[:, 0]) <= expected_markers
        assert not set(imputed[:, 0]) & test_markers
        assert len(selected) == len(labels) == len(imputed)
    assert len(imputation_fits[-1]) == len(train)
    assert all(len(a) < len(train) for a in imputation_fits[:-1])
    model = search.best_estimator_
    before = model.named_steps["impute"]._fit_X.copy()
    model.predict(X.iloc[test])
    np.testing.assert_array_equal(before, model.named_steps["impute"]._fit_X)


def test_constant_holdout_signal_cannot_create_training_feature(monkeypatch):
    X = pd.DataFrame({"stable": [0.1, 0.2, 0.3, 0.4] * 4, "holdout_only": [0.0] * 16})
    y = np.tile(np.arange(4), 4)
    monkeypatch.setattr(s, "mutual_info_classif", lambda X, y, **k: np.ones(X.shape[1]))
    pipeline = s.build_pipeline(features=1, estimator=DummyClassifier())
    pipeline.fit(X, y)
    assert pipeline.named_steps["variance"].get_support().tolist() == [True, False]
    pipeline.predict(pd.DataFrame({"stable": [0.9], "holdout_only": [1.0]}))
    assert pipeline.named_steps["variance"].get_support().tolist() == [True, False]
    with pytest.raises(ValueError, match="nonconstant"):
        s.build_pipeline(features=2, estimator=DummyClassifier()).fit(X, y)


def test_xgboost_configuration_is_explicit_without_training():
    model = s.build_pipeline(features=600).named_steps["model"]
    assert model.get_params()["objective"] == "multi:softprob"
    assert model.get_params()["n_estimators"] == 400
    assert model.get_params()["random_state"] == 42


def test_metric_class_order_and_macro_definitions():
    class Perfect:
        classes_ = np.arange(4)
        def predict(self, X): return np.arange(4)
        def predict_proba(self, X): return np.eye(4)
    metrics = s.evaluate(Perfect(), np.zeros((4, 2)), np.arange(4))
    assert metrics["accuracy"] == 1
    assert metrics["classification_report"]["macro avg"]["f1-score"] == 1
    assert list(metrics["roc_auc_ovr_per_class"]) == list(s.LABELS)
    assert metrics["confusion_matrix"] == np.eye(4, dtype=int).tolist()
    bad = Perfect(); bad.classes_ = np.arange(4)[::-1]
    with pytest.raises(ValueError, match="class order"):
        s.evaluate(bad, np.zeros((4, 2)), np.arange(4))


def test_execution_rejects_historical_preimputed_input_without_reading_data(tmp_path):
    config = json.loads((__import__("pathlib").Path("config/subtype.example.json")).read_text())
    config.update(primary_tumour_verified=True, input_preprocessing="historical_preimputed")
    path = tmp_path / "config.json"; path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="unimputed"):
        s.main(["--config", str(path), "--execute"])


def test_default_cli_validates_without_training_or_writing(tmp_path, monkeypatch, capsys):
    matrix, clinical = fixture_inputs()
    matrix.to_csv(tmp_path / "matrix.csv"); clinical.to_csv(tmp_path / "clinical.csv", index=False)
    config = {"methylation_csv": "matrix.csv", "clinical_csv": "clinical.csv", "output_dir": "run",
              "features": 2, "seed": 42, "test_size": 0.2, "cv_folds": 5,
              "input_preprocessing": "unimputed", "primary_tumour_verified": True}
    path = tmp_path / "config.json"; path.write_text(json.dumps(config))
    def forbidden(*args, **kwargs): raise AssertionError("validation trained a model")
    monkeypatch.setattr(s, "fit_training", forbidden)
    s.main(["--config", str(path)])
    assert "validate_only" in capsys.readouterr().out
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("field,value", [("features", 0), ("features", True), ("seed", -1),
                                        ("cv_folds", 5.0), ("test_size", True), ("output_dir", "")])
def test_cli_rejects_invalid_configuration_before_loading_data(tmp_path, field, value):
    config = json.loads((__import__("pathlib").Path("config/subtype.example.json")).read_text())
    config.update(primary_tumour_verified=True)
    config[field] = value
    path = tmp_path / "config.json"; path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        s.main(["--config", str(path)])
