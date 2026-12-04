import os
import glob

import numpy as np
import pandas as pd
import pytest

from heart_metrics.discovery import Geometry
from heart_metrics.classify import (landmark_features, classify_analysis, classify_snapshot,
	FeatureReference, load_classifiers)

LABELS = ["1", "2", "3", "4", "6", "7", "8"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(ROOT, "reference", "training_predicted_landmarks.csv")
# katalog wyników treningu z prawdziwymi klasyfikatorami (opcjonalnie)
TRAINING_RESULTS = os.environ.get("KPD_TRAINING_RESULTS", "")


def unit_geometry():
	return Geometry(rows=256, cols=256, row_spacing_mm=1.0, col_spacing_mm=1.0, slice_spacing_mm=1.0)


def test_feature_convention_matches_training():
	g = Geometry(rows=256, cols=256, row_spacing_mm=2.0, col_spacing_mm=3.0, slice_spacing_mm=5.0)
	points = {"1": (0, 0, 10), "2": (2, 10, 0)}  # (warstwa, y, x)
	f = landmark_features(points, g, ["1", "2"])
	# x * PixelSpacing[0] (=2), y * PixelSpacing[1] (=3), z * 5; potem odjęcie środka
	expected = np.array([[20, 0, 0], [0, 30, 10]], dtype=float)
	expected -= expected.mean(axis=0)
	assert f.tolist() == np.round(expected).astype(int).ravel().tolist()
	assert landmark_features({"1": (0, 0, 0)}, g, ["1", "2"]) is None


class Fixed:
	def __init__(self, label, decision):
		self.label, self.decision = label, decision
	def predict(self, X): return np.array([self.label])
	def decision_function(self, X): return np.array([self.decision])


def test_majority_vote():
	clfs = [("a", Fixed(True, 1.0)), ("b", Fixed(True, 0.5)), ("c", Fixed(False, -0.2))]
	r = classify_analysis(np.zeros(21), clfs)
	assert r["predicted_label"] == "HLHS" and r["hlhs_votes"] == 2 and r["decision_min"] == -0.2


def reference_rows():
	return pd.read_csv(REFERENCE)


def test_reference_detects_reversed_slice_order():
	ref = FeatureReference(REFERENCE, LABELS)
	df = reference_rows()
	cols = [f"A{l}{a}" for l in LABELS for a in "XYZ"]
	flagged_normal = flagged_flipped = 0
	for _, row in df.iterrows():
		f = row[cols].to_numpy(dtype=float).copy()
		flagged_normal += ref.check(f)["z_orientation_suspect"]
		f[2::3] *= -1
		flagged_flipped += ref.check(f)["z_orientation_suspect"]
	assert flagged_normal == 0
	assert flagged_flipped >= 0.9 * len(df)


def test_classify_snapshot_handles_missing_landmarks():
	pl = pd.DataFrame([{"study_id": "s", "analysis_id": "a", "landmark": "1", "n_models_valid": 5,
		"consensus_slice": 1.0, "consensus_y_px": 1.0, "consensus_x_px": 1.0, "accepted_default": True, "spread_max_mm": 1.0}])
	out = classify_snapshot(pl, {"a": unit_geometry()}, LABELS, [("x", Fixed(True, 1.0))])
	assert out.iloc[0]["status"] == "missing_landmarks" and out.iloc[0]["predicted_label"] == "unknown"


@pytest.mark.skipif(not glob.glob(os.path.join(TRAINING_RESULTS, "classifier", "*.pkl")),
	reason="set KPD_TRAINING_RESULTS to the training results directory")
def test_real_classifiers_reproduce_training_results():
	"""Punkty z predicted_annotation_location_split<i>.csv przepuszczone przez landmark_features
	i klasyfikator foldu i dają te same wyniki co w classification_results_test.txt (78/79)."""
	classifiers = load_classifiers(os.path.join(TRAINING_RESULTS, "classifier"))
	assert len(classifiers) == 5
	cols = [f"A{l}{a}" for l in LABELS for a in "XYZ"]
	correct = total = 0
	for i in range(5):
		df = pd.read_csv(os.path.join(TRAINING_RESULTS, f"predicted_annotation_location_split{i:02d}.csv"))
		for _, row in df.iterrows():
			rel = row[cols].to_numpy(dtype=float).reshape(-1, 3)
			points = {l: (z, y, x) for l, (x, y, z) in zip(LABELS, rel)}  # jednostka 1 mm/px
			f = landmark_features(points, unit_geometry(), LABELS)
			pred = classify_analysis(f, [classifiers[i]])["predicted_label"] == "HLHS"
			correct += pred == (row["PATIENT"] == 1)
			total += 1
	assert (correct, total) == (78, 79)


def test_reliability_requires_good_landmarks():
	from heart_metrics.classify import reliability
	good = {"status": "ok", "n_landmarks_accepted": 7, "z_orientation_suspect": False, "feature_distance": 0.8}
	assert reliability(good, 7, 1.5) == (True, "")
	ok, why = reliability({**good, "n_landmarks_accepted": 0, "feature_distance": 1.74}, 7, 1.5)
	assert not ok and "accepted_landmarks=0/7" in why and "feature_distance" in why
	assert not reliability({**good, "z_orientation_suspect": True}, 7, 1.5)[0]
	assert not reliability({"status": "missing_landmarks"}, 7, 1.5)[0]
