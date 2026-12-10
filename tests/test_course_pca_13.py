"""Educational regression checks for Lecture 4-3 and PS05 PCA rules."""

import json
from pathlib import Path

import numpy as np

from secom_baselines.dimensionality import course_dimension_criteria


def test_ps05_breast_cancer_example() -> None:

    path = Path(__file__).resolve().parents[1] / "docs/course/PS05_WDBC_SPECTRUM.json"
    evidence = json.loads(path.read_text())
    values = np.asarray(evidence["normalized_eigenvalues"])
    result = course_dimension_criteria(values)

    assert evidence["training_rows"] == 455
    assert evidence["features"] == 30
    assert result == {
        "kaiser": 6,
        "broken_stick": 3,
        "elbow": 1,
        "condition_eigen_10": 5,
        "cumulative_gt_95": 10,
    }
    assert course_dimension_criteria(values * 455 / 454) == result


def test_course_thresholds_are_strict_where_stated() -> None:

    equal_stick = course_dimension_criteria(np.array([0.75, 0.25]))
    assert equal_stick["broken_stick"] == 2
    assert course_dimension_criteria(np.array([0.95, 0.05]))["cumulative_gt_95"] == 2
    assert course_dimension_criteria(np.array([10.0, 1.0, 0.0]))["condition_eigen_10"] == 2
    assert course_dimension_criteria(np.array([2.0, 1.0, 1.0]))["kaiser"] == 1
