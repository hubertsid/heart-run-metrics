"""Dataset of physician-verified landmarks: only formal, complete verifications; correct coordinates."""
import json
import os

import numpy as np
import pytest

from conftest import make_analysis
from heart_metrics.discovery import Analysis, read_geometry
from heart_metrics.verified import collect, load_consent, training_table

LABELS = ["1", "2", "3", "4", "6", "7", "8"]


def write_verification(path, state="completed", formal=True, statuses=None, corrected=None):
	statuses = statuses or {l: "approved" for l in LABELS}
	points = {}
	for i, label in enumerate(LABELS):
		entry = {"status": statuses[label], "original": {"x": 10.0 + i, "y": 20.0 + i, "z": 1}}
		if statuses[label] == "corrected":
			entry["corrected"] = corrected or {"x": 50.0, "y": 60.0, "z": 0}
		points[label] = entry
	os.makedirs(os.path.join(path, "verification"), exist_ok=True)
	with open(os.path.join(path, "verification", "verification.json"), "w") as f:
		json.dump({"schema": "heartsystem.verification.v1", "state": state, "formal": formal, "points": points,
			"completed_by": "lekarz.test", "completed_at": "2026-11-22T10:00:00+00:00"}, f)


@pytest.fixture
def studies(tmp_path):
	root = str(tmp_path)
	analyses, geometries = [], {}
	variants = {
		"ok": dict(statuses={**{l: "approved" for l in LABELS}, "3": "corrected"}),
		"demo": dict(formal=False),
		"rejected": dict(statuses={**{l: "approved" for l in LABELS}, "4": "rejected"}),
		"open": dict(state="in_progress"),
		"pending": dict(statuses={**{l: "approved" for l in LABELS}, "8": "pending"}),
	}
	for name, options in variants.items():
		path = make_analysis(root, f"s_{name}", f"a_{name}")
		write_verification(path, **options)
		analysis = Analysis(study_id=f"s_{name}", analysis_id=f"a_{name}", path=path)
		analyses.append(analysis)
		geometries[analysis.analysis_id] = read_geometry(analysis)
	return analyses, geometries


def test_only_formal_complete_verifications_enter_the_dataset(studies):
	analyses, geometries = studies
	rows, excluded = collect(analyses, geometries, LABELS, consent={"s_ok"}, require_consent=True)
	assert set(rows["analysis_id"]) == {"a_ok"} and len(rows) == 7
	reasons = dict(zip(excluded["analysis_id"], excluded["reason"]))
	assert reasons == {"a_demo": "not_formal", "a_rejected": "needs_review", "a_open": "in_progress",
		"a_pending": "incomplete"}


def test_consent_is_required_by_default(studies):
	analyses, geometries = studies
	rows, excluded = collect(analyses, geometries, LABELS, consent=set(), require_consent=True)
	assert rows.empty and "no_consent" in set(excluded["reason"])
	rows, _ = collect(analyses, geometries, LABELS, consent=set(), require_consent=False)
	assert set(rows["analysis_id"]) == {"a_ok"}


def test_labels_use_physician_correction_and_correct_mm(studies):
	analyses, geometries = studies
	rows, _ = collect(analyses, geometries, LABELS, consent={"s_ok"})
	rows = rows.set_index("landmark")
	g = geometries["a_ok"]       # rows spacing 1.5 mm, cols 1.25 mm, slices 2 mm (conftest)
	corrected = rows.loc["3"]
	assert corrected["label_source"] == "physician_corrected"
	assert (corrected["x_px"], corrected["y_px"], corrected["slice"]) == (50.0, 60.0, 0)
	assert np.allclose([corrected["x_mm"], corrected["y_mm"], corrected["z_mm"]],
		[50.0 * g.col_spacing_mm, 60.0 * g.row_spacing_mm, 0.0])
	approved = rows.loc["1"]
	assert approved["label_source"] == "cnn_approved"
	assert np.allclose([approved["x_mm"], approved["y_mm"], approved["z_mm"]],
		[10.0 * g.col_spacing_mm, 20.0 * g.row_spacing_mm, 1 * g.slice_spacing_mm])
	assert "lekarz.test" in set(rows["verified_by"])


def test_training_table_matches_reference_format(studies):
	analyses, geometries = studies
	rows, _ = collect(analyses, geometries, LABELS, consent={"s_ok"})
	table = training_table(rows, LABELS)
	assert list(table.columns) == ["ID", "PATIENT"] + [f"A{l}{a}" for l in LABELS for a in "XYZ"]
	for axis in "XYZ":
		assert abs(table[[f"A{l}{axis}" for l in LABELS]].iloc[0].sum()) < 1e-9   # centred per case


def test_consent_file_formats(tmp_path):
	lines = tmp_path / "consent.txt"
	lines.write_text("# lista\ns1\ns2\n")
	assert load_consent(str(lines)) == {"s1", "s2"}
	js = tmp_path / "consent.json"
	js.write_text(json.dumps({"study_ids": ["s3"]}))
	assert load_consent(str(js)) == {"s3"}
	assert load_consent("") == set()
