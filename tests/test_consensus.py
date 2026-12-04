import numpy as np
import pytest

from heart_metrics.discovery import Geometry
from heart_metrics.consensus import (landmark_consensus, plausibility_violations, is_accepted,
	reference_distance_ranges, to_original_pixels)
from heart_metrics.ensemble import heatmap_peak, squeeze_heatmap, order_output_keys

GEOM = Geometry(rows=128, cols=96, row_spacing_mm=1.5, col_spacing_mm=1.25, slice_spacing_mm=2.0)


def test_pixel_mapping_scales_xy_but_not_z(point):
	z, y, x = to_original_pixels(point(10, 32, 32), GEOM)
	assert (z, y, x) == (10.0, 64.0, 48.0)  # 128/64 i 96/64


def test_perfect_agreement_has_zero_spread(point):
	pts = {f"m{i}": point(10, 20, 30) for i in range(5)}
	row, per_model = landmark_consensus(pts, GEOM)
	assert row["n_models_valid"] == 5
	assert row["spread_max_mm"] == pytest.approx(0.0)
	assert row["consensus_slice"] == pytest.approx(10.0)
	assert row["consensus_x_px"] == pytest.approx(30 * 96 / 64)
	assert all(m["dist_to_loo_consensus_mm"] == pytest.approx(0.0) for m in per_model.values())


def test_median_is_robust_to_one_outlier(point):
	pts = {f"m{i}": point(10, 20, 30) for i in range(4)}
	pts["m4"] = point(30, 60, 60)
	row, per_model = landmark_consensus(pts, GEOM)
	assert row["consensus_slice"] == pytest.approx(10.0)
	assert row["spread_mean_mm"] < row["spread_max_mm"]
	assert per_model["m4"]["dist_to_loo_consensus_mm"] > 30
	assert per_model["m0"]["dist_to_loo_consensus_mm"] == pytest.approx(0.0)


def test_constant_heatmaps_do_not_vote(point):
	pts = {f"m{i}": point(10, 20, 30) for i in range(3)}
	pts["m3"] = point(0, 0, 0, peak=0.0, constant=True)
	row, per_model = landmark_consensus(pts, GEOM)
	assert row["n_models_valid"] == 3
	assert row["spread_max_mm"] == pytest.approx(0.0)
	assert per_model["m3"]["voted"] is False


def test_no_valid_models(point):
	row, per_model = landmark_consensus({"m0": point(0, 0, 0, 0.0, True)}, GEOM)
	assert row == {"n_models_valid": 0}
	assert not is_accepted(row, 5.0, 1)


def test_min_peak_filter(point):
	pts = {"m0": point(10, 20, 30, peak=0.9), "m1": point(10, 20, 30, peak=0.1)}
	row, _ = landmark_consensus(pts, GEOM, min_peak=0.5)
	assert row["n_models_valid"] == 1


def test_acceptance_rules():
	base = {"n_models_valid": 5, "spread_max_mm": 3.0, "anatomical_ok": True}
	assert is_accepted(base, 5.0, 3)
	assert not is_accepted({**base, "spread_max_mm": 6.0}, 5.0, 3)
	assert not is_accepted({**base, "n_models_valid": 2}, 5.0, 3)
	assert not is_accepted({**base, "anatomical_ok": False}, 5.0, 3)


def test_plausibility_flags_only_the_outlier():
	pts = {"1": np.array([0., 0., 0.]), "2": np.array([0., 0., 10.]), "3": np.array([0., 10., 0.]),
		"4": np.array([0., 200., 200.])}
	ranges = {(a, b): (5.0, 20.0) for a, b in [("1", "2"), ("1", "3"), ("2", "3"), ("1", "4"), ("2", "4"), ("3", "4")]}
	violations, pairs = plausibility_violations(pts, ranges)
	assert violations["4"] == 3 and pairs["4"] == 3
	flagged = {l for l in pts if violations[l] * 2 > pairs[l]}
	assert flagged == {"4"}


def test_reference_ranges_from_annotation_csv(tmp_path):
	rows = []
	for i in range(20):
		rows.append({"ID": f"p{i}", "PATIENT": 1, "A1X": 0, "A1Y": 0, "A1Z": 0,
			"A2X": 10 + i * 0.1, "A2Y": 0, "A2Z": 0, "A3X": "nan", "A3Y": "", "A3Z": 0})
	import pandas as pd
	path = tmp_path / "annotation_location.csv"
	pd.DataFrame(rows).to_csv(path, index=False)
	ranges = reference_distance_ranges(path, ["1", "2", "3"])
	assert ("1", "2") in ranges and ("1", "3") not in ranges
	lo, hi = ranges[("1", "2")]
	assert lo < 10 and hi > 11.9


def test_heatmap_helpers():
	h = np.zeros((1, 4, 5, 6, 1), dtype=np.float32)
	h[0, 2, 3, 4, 0] = 7.0
	sq = squeeze_heatmap(h)
	assert sq.shape == (4, 5, 6)
	p = heatmap_peak(sq)
	assert (p["z"], p["y"], p["x"], p["peak"], p["constant"]) == (2, 3, 4, 7.0, False)
	assert heatmap_peak(np.zeros((2, 2, 2)))["constant"] is True


def test_output_key_ordering():
	assert order_output_keys(["out_L3", "out_L1", "out_L2"], ["1", "2", "3"]) == ["out_L1", "out_L2", "out_L3"]
	assert order_output_keys(["output_10", "output_2", "output_0"], ["a", "b", "c"]) == ["output_0", "output_2", "output_10"]
	with pytest.raises(ValueError):
		order_output_keys(["output_0"], ["1", "2"])
