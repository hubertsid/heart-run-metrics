"""Klasyfikacja HLHS / kontrola na podstawie konsensusu punktów.

Cechy budowane dokładnie jak w keypoint_detection_heart (classification.py + general.py):
  - punkt (x_px, y_px, warstwa) -> mm: x * PixelSpacing[0], y * PixelSpacing[1], warstwa * odstęp warstw,
  - odjęcie środka ciężkości wszystkich punktów (get_relative_pixel_values),
  - kolejność A<l>X, A<l>Y, A<l>Z dla etykiet 1,2,3,4,6,7,8, zaokrąglenie do liczb całkowitych (prepare_data).
Klasyfikatory: liniowe SVM foldów (classifier_hlhs_detection_<i>.pkl), wynik = głosowanie większościowe.

To wynik badawczy, nie diagnoza.
"""
import os
import glob
import json
import pickle
import warnings

import numpy as np
import pandas as pd


def load_classifiers(classifiers_dir):
	"""Klasyfikatory foldów posortowane po numerze; pusta lista, gdy katalogu nie ma."""
	paths = sorted(glob.glob(os.path.join(classifiers_dir, "classifier_hlhs_detection_*.pkl")),
		key=lambda p: int(os.path.splitext(p)[0].rsplit("_", 1)[-1]))
	classifiers = []
	for path in paths:
		with warnings.catch_warnings():
			warnings.simplefilter("ignore")  # pickle ze starszej wersji scikit-learn
			with open(path, "rb") as f:
				classifiers.append((os.path.basename(path), pickle.load(f)))
	return classifiers


def landmark_features(points_px, geometry, labels):
	"""points_px: {etykieta: (warstwa, y_px, x_px)} -> wektor 21 cech (int) albo None, gdy brakuje punktu."""
	if any(str(l) not in points_px for l in labels):
		return None
	mm = []
	for label in labels:
		slice_index, y_px, x_px = points_px[str(label)]
		# konwencja treningu: x mnożony przez PixelSpacing[0], y przez PixelSpacing[1]
		mm.append([x_px * geometry.row_spacing_mm, y_px * geometry.col_spacing_mm,
			slice_index * geometry.slice_spacing_mm])
	mm = np.array(mm, dtype=float)
	relative = mm - mm.mean(axis=0)
	return np.round(relative).astype(int).ravel()


class FeatureReference:
	"""Statystyki cech ze zbioru referencyjnego (predykcje sieci na foldach testowych treningu).
	Służą do kontroli orientacji osi z i do oceny, czy badanie odstaje od danych treningowych."""

	def __init__(self, reference_csv, labels):
		df = pd.read_csv(reference_csv)
		self.columns = [f"A{l}{axis}" for l in labels for axis in "XYZ"]
		X = df[self.columns].apply(pd.to_numeric, errors="coerce").dropna()
		y = df.loc[X.index, "PATIENT"].astype(int).to_numpy()
		X = X.to_numpy(dtype=float)
		self.class_means = {int(c): X[y == c].mean(axis=0) for c in np.unique(y)}
		self.std = X.std(axis=0) + 1e-6
		z_columns = np.array([c.endswith("Z") for c in self.columns])
		self.z_mask = z_columns

	def distance(self, features):
		"""Najmniejsza standaryzowana odległość (RMS z-score) do średniej którejś klasy."""
		return min(float(np.sqrt(np.mean(((features - m) / self.std) ** 2))) for m in self.class_means.values())

	def check(self, features):
		features = np.asarray(features, dtype=float)
		flipped = features.copy()
		flipped[self.z_mask] *= -1
		d, d_flip = self.distance(features), self.distance(flipped)
		# odwrócona oś z pasuje do danych treningowych wyraźnie lepiej -> podejrzenie odwrotnej kolejności warstw
		return {"feature_distance": d, "feature_distance_z_flipped": d_flip,
			"z_orientation_suspect": bool(d_flip < 0.6 * d)}


def classify_analysis(features, classifiers):
	votes, decisions = [], []
	X = np.asarray(features).reshape(1, -1)
	for _, clf in classifiers:
		votes.append(bool(clf.predict(X)[0]))
		if hasattr(clf, "decision_function"):
			decisions.append(float(clf.decision_function(X)[0]))
	hlhs_votes = int(sum(votes))
	result = {"n_classifiers": len(classifiers), "hlhs_votes": hlhs_votes,
		"vote_fraction_hlhs": hlhs_votes / len(classifiers),
		"predicted_label": "HLHS" if hlhs_votes * 2 > len(classifiers) else "control"}
	if decisions:
		result.update({"decision_mean": float(np.mean(decisions)), "decision_min": float(np.min(decisions)),
			"decision_max": float(np.max(decisions))})
	return result


def reliability(row, n_labels, max_feature_distance):
	"""Wynik jest wiarygodny tylko przy dobrych punktach: klasyfikator zawsze coś odpowie,
	także na błędnych punktach (np. dla losowego wejścia pewnie wskazuje jedną klasę)."""
	reasons = []
	if row.get("status") != "ok":
		reasons.append(row.get("status", "not_classified"))
	if row.get("n_landmarks_accepted", 0) < n_labels:
		reasons.append(f"accepted_landmarks={row.get('n_landmarks_accepted', 0)}/{n_labels}")
	if row.get("z_orientation_suspect"):
		reasons.append("z_orientation_suspect")
	distance = row.get("feature_distance")
	if distance is not None and distance > max_feature_distance:
		reasons.append(f"feature_distance={distance:.2f}>{max_feature_distance}")
	return not reasons, ";".join(reasons)


def classify_snapshot(pseudo_labels, geometries, labels, classifiers, reference=None, max_feature_distance=1.5):
	"""Jeden wiersz na analizę. geometries: {analysis_id: Geometry}."""
	rows = []
	if pseudo_labels.empty or not classifiers:
		return pd.DataFrame(rows)
	labels = [str(l) for l in labels]
	for analysis_id, group in pseudo_labels.groupby("analysis_id", sort=False):
		group = group[group["n_models_valid"] > 0]
		points = {str(r.landmark): (r.consensus_slice, r.consensus_y_px, r.consensus_x_px) for r in group.itertuples()}
		row = {"study_id": group["study_id"].iloc[0] if len(group) else "", "analysis_id": analysis_id,
			"n_landmarks": len(points), "n_landmarks_accepted": int(group["accepted_default"].sum()),
			"spread_max_mm": float(group["spread_max_mm"].max()) if len(group) else np.nan}
		features = landmark_features(points, geometries[analysis_id], labels) if analysis_id in geometries else None
		if features is None:
			row.update({"predicted_label": "unknown", "status": "missing_landmarks"})
		else:
			row.update(classify_analysis(features, classifiers))
			row["status"] = "ok"
			if reference is not None:
				row.update(reference.check(features))
			row["features"] = json.dumps(dict(zip([f"A{l}{a}" for l in labels for a in "XYZ"], features.tolist())))
		row["reliable"], row["unreliable_reasons"] = reliability(row, len(labels), max_feature_distance)
		rows.append(row)
	return pd.DataFrame(rows)
