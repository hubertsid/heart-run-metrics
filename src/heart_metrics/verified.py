"""Dataset of landmark positions verified by a physician (for future retraining).

Source: verification/verification.json written by heartsystem-web next to each analysis. The CNN result
is never modified; this module only reads decisions. An analysis enters the dataset only if:
  - the verification is completed and formal (a logged-in physician, not demo mode),
  - every landmark is approved or corrected (any rejected point -> 'needs_review', not training data),
  - consent for research use is recorded (consent file), unless require_consent is switched off.
Labels: approved point -> the CNN position the physician saw; corrected point -> the physician's position.
Positions are image pixels of the analysed slices (x, y) and the slice index z; they are converted to mm
with the analysis geometry, as for the training reference (A<l>X/Y/Z, centred per case).
No DICOM header data is copied: the dataset refers to input.npy of the analysis.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .consensus import to_mm

SCHEMA = "heartsystem.verification.v1"


def verification_path(analysis):
	return os.path.join(analysis.path, "verification", "verification.json")


def load_consent(path):
	"""Study ids with consent: one per line, or a JSON list / {"study_ids": [...]}."""
	if not path or not os.path.exists(path):
		return set()
	text = Path(path).read_text(encoding="utf-8").strip()
	try:
		data = json.loads(text)
		ids = data.get("study_ids", []) if isinstance(data, dict) else data
	except ValueError:
		ids = [line.split(",")[0] for line in text.splitlines()]
	return {str(i).strip() for i in ids if str(i).strip() and not str(i).startswith("#")}


def eligibility(data, labels, consent, require_consent, study_id):
	"""(included, reason)."""
	if not isinstance(data, dict) or data.get("schema") != SCHEMA:
		return False, "not_verified"
	if data.get("state") != "completed":
		return False, "in_progress"
	if not data.get("formal"):
		return False, "not_formal"
	points = data.get("points") or {}
	statuses = [(points.get(l) or {}).get("status") for l in labels]
	if "rejected" in statuses:
		return False, "needs_review"
	if any(s not in ("approved", "corrected") for s in statuses):
		return False, "incomplete"
	if require_consent and study_id not in consent:
		return False, "no_consent"
	return True, "included"


def collect(analyses, geometries, labels, consent=frozenset(), require_consent=True):
	"""Returns (rows: one per analysis x landmark of included analyses, excluded: one per analysis)."""
	labels = [str(l) for l in labels]
	rows, excluded = [], []
	for analysis in analyses:
		path = verification_path(analysis)
		if not os.path.exists(path):
			continue
		try:
			with open(path, encoding="utf-8") as f:
				data = json.load(f)
		except (OSError, ValueError):
			excluded.append({"study_id": analysis.study_id, "analysis_id": analysis.analysis_id, "reason": "unreadable"})
			continue
		ok, reason = eligibility(data, labels, consent, require_consent, analysis.study_id)
		geometry = geometries.get(analysis.analysis_id)
		if ok and geometry is None:
			ok, reason = False, "no_geometry"
		if not ok:
			excluded.append({"study_id": analysis.study_id, "analysis_id": analysis.analysis_id, "reason": reason})
			continue
		for label in labels:
			entry = data["points"][label]
			position = entry["corrected"] if entry["status"] == "corrected" else entry["original"]
			z_mm, y_mm, x_mm = to_mm(float(position["z"]), float(position["y"]), float(position["x"]), geometry)
			rows.append({"study_id": analysis.study_id, "analysis_id": analysis.analysis_id, "landmark": label,
				"label_source": "physician_corrected" if entry["status"] == "corrected" else "cnn_approved",
				"slice": int(position["z"]), "y_px": float(position["y"]), "x_px": float(position["x"]),
				"z_mm": float(z_mm), "y_mm": float(y_mm), "x_mm": float(x_mm),
				"verified_by": data.get("completed_by") or "", "completed_at": data.get("completed_at") or "",
				"input_path": analysis.input_path})
	return pd.DataFrame(rows), pd.DataFrame(excluded)


def training_table(rows, labels):
	"""Wide table in the format of the training reference: ID + A<l>X/Y/Z in mm, centred per case."""
	if rows.empty:
		return pd.DataFrame()
	out = []
	for analysis_id, group in rows.groupby("analysis_id", sort=True):
		by = {r.landmark: (r.x_mm, r.y_mm, r.z_mm) for r in group.itertuples()}
		points = np.array([by[str(l)] for l in labels])
		centred = points - points.mean(axis=0)
		record = {"ID": analysis_id, "PATIENT": ""}          # diagnosis is not part of the verification
		for l, (x, y, z) in zip(labels, centred):
			record.update({f"A{l}X": x, f"A{l}Y": y, f"A{l}Z": z})
		out.append(record)
	return pd.DataFrame(out)
