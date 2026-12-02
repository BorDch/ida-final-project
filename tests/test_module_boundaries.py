"""Checks for the extracted evaluation and reporting interfaces."""

import numpy as np
import pandas as pd

from secom_baselines import evaluation, experiment, reporting


def test_existing_experiment_imports_remain_available() -> None:

    assert experiment.models is evaluation.models
    assert experiment.selected_original_feature is evaluation.selected_original_feature
    assert experiment.write_results is reporting.write_results
    assert experiment.SEED == evaluation.SEED == 42


def test_evaluation_returns_fold_metrics_and_ordered_oof_rows() -> None:

    X_train = pd.DataFrame({"sensor": [0.0, 1.0, 2.0, 3.0]})
    y_train = pd.Series([0, 0, 1, 1])
    X_validation = pd.DataFrame({"sensor": [0.5, 2.5]})
    y_validation = pd.Series([0, 1])

    fitted = evaluation.models()["dummy"].fit(X_train, y_train)
    fold_record, oof_records = evaluation.evaluate_fold(
        fitted,
        "dummy",
        1,
        X_validation,
        y_validation,
        np.array([8, 9]),
    )

    assert fold_record["average_precision"] == 0.5
    assert fold_record["roc_auc"] == 0.5
    assert fold_record["balanced_accuracy"] == 0.5
    assert [record["row_index"] for record in oof_records] == [8, 9]
    assert [record["y_true"] for record in oof_records] == [0, 1]
    assert [record["prediction_0_5"] for record in oof_records] == [0, 0]
