"""Classification is taken from heart-backend results (no SVM files needed in run-metrics)."""
import json
import os

import pandas as pd

from conftest import make_analysis
from heart_metrics.backend_classification import read_backend_classification, reliability
from heart_metrics.discovery import Analysis
from heart_metrics.metrics import backend_classifications


def backend_result(path, **overrides):
	data = {"status": "complete", "label": "HLHS", "votes": {"HLHS": 5, "control": 0}, "n_models": 5,
		"agreement": 1.0, "mean_decision_value": 2.4, "review_required": False, "warnings": [],
		"models": [{"name": f"m{i}", "decision_value": 2.0 + i / 10} for i in range(5)],
		"classifier": {"name": "hlhs_svm_v1", "sha256": "abc"}, "spacing_source": "ImagePositionPatient_along_normal"}
	data.update(overrides)
	with open(os.path.join(path, "result", "classification.json"), "w") as f:
		json.dump(data, f)


def analysis(root, name, **overrides):
	path = make_analysis(root, f"s_{name}", f"a_{name}")
	if overrides.get("missing") is None:
		backend_result(path, **{k: v for k, v in overrides.items() if k != "missing"})
	return Analysis(study_id=f"s_{name}", analysis_id=f"a_{name}", path=path)


def test_reads_backend_result(tmp_path):
	row = read_backend_classification(analysis(str(tmp_path), "ok"))
	assert row["source"] == "backend" and row["status"] == "complete" and row["predicted_label"] == "HLHS"
	assert (row["hlhs_votes"], row["control_votes"], row["n_classifiers"]) == (5, 0, 5)
	assert row["decision_min"] == 2.0 and row["decision_max"] == 2.4 and row["classifier_sha256"] == "abc"


def test_missing_classification_is_reported(tmp_path):
	row = read_backend_classification(analysis(str(tmp_path), "old", missing=True))
	assert row["status"] == "missing" and row["predicted_label"] == ""


def test_reliability_rules():
	base = {"status": "complete", "predicted_label": "control", "review_required": False, "plausibility_state": "ok"}
	assert reliability(base) == (True, "")
	assert reliability({**base, "review_required": True})[1] == "backend_review"
	assert reliability({**base, "plausibility_state": "strong"})[1] == "plausibility=strong"
	assert reliability({**base, "predicted_label": "undetermined"})[1] == "no_class"
	assert reliability({**base, "status": "unavailable"})[1] == "status=unavailable"


def test_table_combines_backend_and_plausibility(tmp_path):
	root = str(tmp_path)
	analyses = [analysis(root, "ok"), analysis(root, "review", review_required=True, warnings=["Models disagree"]),
		analysis(root, "old", missing=True)]
	plausibility = pd.DataFrame([
		{"analysis_id": "a_ok", "source": "primary", "plausibility_state": "ok"},
		{"analysis_id": "a_ok", "source": "consensus", "plausibility_state": "strong"},   # consensus does not matter
		{"analysis_id": "a_review", "source": "primary", "plausibility_state": "warning"}])
	table = backend_classifications(analyses, plausibility).set_index("analysis_id")
	assert table.loc["a_ok", "reliable"] and table.loc["a_ok", "plausibility_state"] == "ok"
	assert not table.loc["a_review", "reliable"]
	assert table.loc["a_review", "unreliable_reasons"] == "backend_review;plausibility=warning"
	assert table.loc["a_old", "status"] == "missing" and not table.loc["a_old", "reliable"]
