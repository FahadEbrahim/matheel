"""Average precision measures the full ranking, independently of the tuning grid."""

import pytest

from matheel.calibration import calibration_report, precision_recall_curve, threshold_tuning_report


@pytest.mark.parametrize(("greater", "expected"), [(True, 5 / 6), (False, 5 / 12)])
@pytest.mark.parametrize("grid", [
    [0, 0.5, 1],
    [1, 0.5, 0],
    [0.9, 0.1, 0.5, 0.5],
    [0.5],
])
def test_average_precision_is_independent_of_grid_and_tie_order(greater, expected, grid):
    for labels in ([1, 1, 0, 0], [1, 0, 1, 0]):
        pairs = list(zip([0.9, 0.5, 0.5, 0.1], labels))
        automatic = precision_recall_curve(pairs, greater_is_match=greater)
        displayed = precision_recall_curve(iter(pairs), thresholds=iter(grid), greater_is_match=greater)
        # Both examples at 0.5 enter together. The two recall increments are each 1/2.
        assert automatic.attrs["average_precision"] == pytest.approx(expected)
        assert displayed.attrs["average_precision"] == automatic.attrs["average_precision"]
        assert displayed["threshold"].tolist() == grid


@pytest.mark.parametrize("report", [calibration_report, threshold_tuning_report])
def test_incomplete_grid_still_restricts_threshold_fitting(report):
    pairs = [(0.9, 1), (0.1, 0)]
    grid = [0.0, 0.1, 0.0]
    result = report(pairs, thresholds=iter(grid))
    assert result["threshold_sweep"]["threshold"].tolist() == grid
    assert result["summary"]["average_precision"] == 1.0
    best = result["summary"]["optimized_threshold"]
    assert best["threshold"] == 0.1
    assert best["candidate_count"] == len(grid)
    assert best["f1"] == pytest.approx(2 / 3)
