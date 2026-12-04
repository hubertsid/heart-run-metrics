"""HLHS/control classification computed by heart-backend, read into the run-metrics tables.

The backend classifies every analysis in its publish stage (5 linear SVMs, weights bundled with the
backend as hlhs_svm_v1.json) and writes result/classification.json; run-metrics does not need its own
classifier files. One row per completed analysis; analyses published before classification existed get
status 'missing' (run notebooks/06_backfill_classification.py in heart-backend to add it).

A classification is marked reliable only when it is complete, has a class, the backend did not ask for
review, and the production model's points pass the statistical plausibility check (same rule as the web app).
"""
import json
import os


def read_backend_classification(analysis):
	"""Row for the classifications table from result/classification.json of one analysis."""
	row = {"study_id": analysis.study_id, "analysis_id": analysis.analysis_id, "source": "backend"}
	path = os.path.join(analysis.result_dir, "classification.json")
	if not os.path.exists(path):
		return {**row, "status": "missing", "predicted_label": ""}
	try:
		with open(path, encoding="utf-8") as f:
			data = json.load(f)
	except (OSError, ValueError):
		return {**row, "status": "unreadable", "predicted_label": ""}
	votes = data.get("votes") or {}
	classifier = data.get("classifier") or {}
	decisions = [m.get("decision_value") for m in data.get("models") or [] if isinstance(m, dict)]
	return {**row,
		"status": data.get("status") or "unknown",
		"predicted_label": data.get("label") or "",
		"hlhs_votes": votes.get("HLHS"), "control_votes": votes.get("control"),
		"n_classifiers": data.get("n_models"), "agreement": data.get("agreement"),
		"decision_mean": data.get("mean_decision_value"),
		"decision_min": min(decisions) if decisions else None, "decision_max": max(decisions) if decisions else None,
		"review_required": bool(data.get("review_required")),
		"backend_warnings": ";".join(data.get("warnings") or []),
		"reason": data.get("reason") or "",
		"spacing_source": data.get("spacing_source") or "",
		"classifier_name": classifier.get("name") or "", "classifier_sha256": classifier.get("sha256") or ""}


def reliability(row):
	"""(reliable, reasons) for a backend classification row (after plausibility_state is added)."""
	reasons = []
	if row.get("status") != "complete":
		reasons.append(f"status={row.get('status')}")
	elif row.get("predicted_label") not in ("HLHS", "control"):
		reasons.append("no_class")
	if row.get("review_required"):
		reasons.append("backend_review")
	if row.get("plausibility_state") in ("warning", "strong"):
		reasons.append(f"plausibility={row['plausibility_state']}")
	return not reasons, ";".join(reasons)
