"""Objective 1 revised workflow. Implementation-ready, unexecuted on research data.

Historical output is curated separately. This module intentionally changes the
historical selection/imputation boundaries and cannot reproduce those results.
"""

import argparse
import csv
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline


LABELS = ("BRCA_Basal", "BRCA_Her2", "BRCA_LumA", "BRCA_LumB")
LABEL_TO_INT = {label: index for index, label in enumerate(LABELS)}
BARCODE = re.compile(
    r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-(\d{2})[A-Z]?"
    r"(?:-\d{2}[A-Z](?:-[A-Z0-9]{4}-\d{2})?)?)?$"
)


def participant_id(value, *, require_primary=False):
    """Accept participant/sample/aliquot barcodes; reject malformed/other tissues.

Participant-only IDs cannot prove tissue type. Their input manifest must certify
one primary tumour per participant. Repeated participants are rejected downstream.
"""
    if not isinstance(value, str):
        raise ValueError("Identifier must be a non-null string")
    match = BARCODE.fullmatch(value.strip().upper())
    if match is None:
        raise ValueError("Malformed TCGA identifier")
    if require_primary and match[2] is not None and match[2] != "01":
        raise ValueError("Only primary solid tumour sample code 01 is accepted")
    return match[1]


def align_inputs(methylation, clinical):
    """Align a feature-by-sample beta matrix to clinical PATIENT_ID/SUBTYPE.

No fitted preprocessing occurs here. Missing/unknown labels, duplicate features,
ambiguous participants, missing labelled tumours and invalid beta values fail.
Extra unlabelled methylation columns are excluded and counted, never guessed.
"""
    if set(clinical.columns) != {"PATIENT_ID", "SUBTYPE"}:
        raise ValueError("Clinical schema must be exactly PATIENT_ID and SUBTYPE")
    if methylation.empty or clinical.empty:
        raise ValueError("Inputs must not be empty")
    if methylation.index.hasnans or methylation.index.has_duplicates:
        raise ValueError("Feature identifiers must be present and unique")
    if any(not isinstance(v, str) or not v.strip() for v in methylation.index):
        raise ValueError("Feature identifiers must be nonempty strings")
    matrix = methylation.copy()
    matrix.columns = [participant_id(v, require_primary=True) for v in matrix.columns]
    if matrix.columns.has_duplicates:
        raise ValueError("Multiple methylation samples map to one participant")
    labels = clinical.copy()
    labels["PATIENT_ID"] = [participant_id(v) for v in labels["PATIENT_ID"]]
    if labels["PATIENT_ID"].duplicated().any():
        raise ValueError("Clinical participant identifiers must be unique")
    if labels["SUBTYPE"].isna().any() or not labels["SUBTYPE"].isin((*LABELS, "BRCA_Normal")).all():
        raise ValueError("Unknown or missing subtype label; resolve upstream")
    normal_count = int((labels["SUBTYPE"] == "BRCA_Normal").sum())
    labels = labels.loc[labels["SUBTYPE"] != "BRCA_Normal"].set_index("PATIENT_ID")
    if set(labels["SUBTYPE"]) != set(LABELS):
        raise ValueError("All four modelling subtypes must be present")
    if not labels.index.isin(matrix.columns).all():
        raise ValueError("A labelled tumour has no methylation profile")
    matrix = matrix.apply(pd.to_numeric, errors="raise")
    values = matrix.to_numpy(dtype=float)
    if np.isinf(values).any() or ((values < 0) | (values > 1)).any():
        raise ValueError("Methylation must be beta values in [0,1] or missing")
    # Canonical participant order makes the split independent of input row order.
    labels = labels.sort_index()
    X = matrix.loc[:, labels.index].T
    y = labels["SUBTYPE"].map(LABEL_TO_INT).astype(int)
    summary = {
        "aligned_participants": len(y), "original_features": X.shape[1],
        "normal_like_excluded": normal_count,
        "unused_methylation_columns": len(matrix.columns) - len(y),
        "class_counts": labels["SUBTYPE"].value_counts().sort_index().to_dict(),
        "missing_beta_values": int(X.isna().sum().sum()),
    }
    return X, y, summary


def read_inputs(methylation_path, clinical_path):
    """Reject duplicate CSV headers before pandas can silently rename them."""
    with Path(methylation_path).open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if len(header) < 2 or len(set(header)) != len(header):
        raise ValueError("Methylation CSV requires a feature ID and unique sample headers")
    matrix = pd.read_csv(methylation_path, index_col=0)
    clinical = pd.read_csv(clinical_path, dtype=str)
    return align_inputs(matrix, clinical)


def split_cohort(X, y, *, test_size=0.2, seed=42, cv_folds=5):
    if not X.index.equals(y.index) or X.index.has_duplicates:
        raise ValueError("Feature/label indices must match with unique participants")
    if not 0 < test_size < 1 or cv_folds < 2:
        raise ValueError("Invalid split fraction or CV fold count")
    if set(y.unique()) != set(range(len(LABELS))):
        raise ValueError("Split requires all four encoded subtype classes")
    train, test = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y
    )
    if y.iloc[train].value_counts().min() < cv_folds:
        raise ValueError("Insufficient training observations per class for stratified CV")
    if set(y.iloc[test]) != set(range(len(LABELS))):
        raise ValueError("Holdout must contain every class")
    return train, test


class StrictSelectKBest(SelectKBest):
    """Fail rather than silently returning fewer features than the declared run."""

    def fit(self, X, y):
        if self.k > X.shape[1]:
            raise ValueError("Requested features exceed nonconstant training features")
        return super().fit(X, y)


def build_pipeline(*, features, seed=42, estimator=None):
    if not isinstance(features, int) or isinstance(features, bool) or features < 1:
        raise ValueError("Feature count must be a positive integer")
    if estimator is None:
        from xgboost import XGBClassifier
        estimator = XGBClassifier(
            objective="multi:softprob", num_class=4, n_estimators=400,
            max_depth=3, learning_rate=0.2, min_child_weight=3, gamma=0.1,
            subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=1,
        )
    return Pipeline([
        ("impute", KNNImputer(n_neighbors=5, weights="uniform", keep_empty_features=True)),
        ("variance", VarianceThreshold()),
        ("select", StrictSelectKBest(partial(mutual_info_classif, random_state=seed), k=features)),
        ("model", estimator),
    ])


def fit_training(X_train, y_train, *, features, seed=42, cv_folds=5, estimator=None,
                 param_grid=None):
    """Only training data is accepted; each CV fit clones the complete pipeline."""
    if features > X_train.shape[1]:
        raise ValueError("Requested feature count exceeds input features")
    if y_train.value_counts().min() < cv_folds:
        raise ValueError("Insufficient observations per training CV fold")
    pipeline = build_pipeline(features=features, seed=seed, estimator=estimator)
    grid = {"model__max_depth": [3, 5, 7]} if param_grid is None else param_grid
    search = GridSearchCV(
        pipeline, grid, scoring="f1_weighted", refit=True,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
        n_jobs=1, error_score="raise",
    )
    return search.fit(X_train, y_train)


def evaluate(model, X_test, y_test):
    """Evaluate once after selection; retain explicit class/probability order."""
    prediction = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    if not np.array_equal(model.classes_, np.arange(4)):
        raise ValueError("Unexpected probability-column class order")
    return {
        "accuracy": accuracy_score(y_test, prediction),
        "classification_report": classification_report(
            y_test, prediction, labels=np.arange(4), target_names=LABELS,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, prediction, labels=np.arange(4)).tolist(),
        "roc_auc_ovr_macro": roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro"),
        "roc_auc_ovr_per_class": dict(zip(LABELS, roc_auc_score(
            y_test, probabilities, multi_class="ovr", average=None
        ).tolist())),
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Explicitly train/evaluate; default only validates")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    required = {"methylation_csv", "clinical_csv", "output_dir", "features", "seed", "test_size",
                "cv_folds", "input_preprocessing", "primary_tumour_verified"}
    if set(config) != required:
        raise ValueError("Configuration fields differ from the documented schema")
    for key in ("features", "seed", "cv_folds"):
        if type(config[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if config["features"] < 1 or not 0 <= config["seed"] < 2**32 or config["cv_folds"] < 2:
        raise ValueError("Invalid feature count, seed or CV fold count")
    if type(config["test_size"]) not in (int, float) or not 0 < config["test_size"] < 1:
        raise ValueError("test_size must be a fraction between zero and one")
    for key in ("methylation_csv", "clinical_csv", "output_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a nonempty local path")
    if config["primary_tumour_verified"] is not True:
        raise ValueError("Verify one primary tumour per participant before loading")
    if config["input_preprocessing"] not in {"unimputed", "historical_preimputed"}:
        raise ValueError("Declare the input imputation lineage")
    # Local paths are relative to the config file, not the current working directory.
    paths = {key: (args.config.parent / config[key]).resolve()
             for key in ("methylation_csv", "clinical_csv", "output_dir")}
    if args.execute and config["input_preprocessing"] != "unimputed":
        raise ValueError("Revised evaluation requires unimputed input; historical global imputation is unresolved")
    X, y, summary = read_inputs(paths["methylation_csv"], paths["clinical_csv"])
    train, test = split_cohort(X, y, test_size=config["test_size"], seed=config["seed"], cv_folds=config["cv_folds"])
    print(json.dumps({"mode": "execute" if args.execute else "validate_only", **summary,
                      "train": len(train), "test": len(test)}, indent=2))
    if not args.execute:
        return
    output = paths["output_dir"]
    repo = Path(__file__).resolve().parents[2]
    if output.is_relative_to(repo) and not output.is_relative_to(repo / "outputs"):
        raise ValueError("Repository outputs must stay inside ignored outputs/")
    if output.exists():
        raise ValueError("Use a new output directory; existing runs cannot be overwritten")
    search = fit_training(X.iloc[train], y.iloc[train], features=config["features"],
                          seed=config["seed"], cv_folds=config["cv_folds"])
    metrics = evaluate(search.best_estimator_, X.iloc[test], y.iloc[test])
    variance_mask = search.best_estimator_.named_steps["variance"].get_support()
    selection_mask = search.best_estimator_.named_steps["select"].get_support()
    selected = X.columns[variance_mask][selection_mask].tolist()
    record = {
        "result_category": "refined_result", "review_status": "execution_completed_unreviewed",
        "method": "O1-REFINED-XGB", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "historical_comparability": "Intentional revisions; not historical reproduction",
        "configuration": config, "cohort": summary,
        "input_sha256": {key: sha256(paths[key]) for key in ("methylation_csv", "clinical_csv")},
        "config_sha256": sha256(args.config), "implementation_sha256": sha256(__file__),
        "environment": {"python": platform.python_version(), **{p: importlib.metadata.version(p)
                       for p in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")}},
        "label_to_int": LABEL_TO_INT, "best_parameters": search.best_params_,
        "training_cv_weighted_f1": search.best_score_,
        "training_cv_candidates": [{"parameters": params, "mean_weighted_f1": float(mean),
                                     "std_weighted_f1": float(std)}
                                    for params, mean, std in zip(search.cv_results_["params"],
                                    search.cv_results_["mean_test_score"], search.cv_results_["std_test_score"])],
        "test_metrics": metrics,
        "selected_features": selected,
        "private_split": {"train": X.index[train].tolist(), "test": X.index[test].tolist()},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Local run saved. Review provenance and metrics before curating any public summary.")


if __name__ == "__main__":
    main()
