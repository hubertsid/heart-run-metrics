"""Konsensus zespołu i miary pewności pseudo-etykiet.

Współrzędne heatmapy (z, y, x) są przeliczane na mm (oś z bez skalowania - okno 34 warstw,
osie x/y przez skalę heatmapa -> oryginalny obraz -> rozdzielczość piksela).
Konsensus to mediana współrzędnych modeli. Rozrzut to odległości modeli od konsensusu.
"""
import itertools

import numpy as np


def to_original_pixels(point, geometry):
	"""Szczyt heatmapy -> (slice, y_px, x_px) w oryginalnym obrazie (jak w predict_annotation_locations.py)."""
	depth, height, width = point["shape"]
	return (float(point["z"]),
		point["y"] * geometry.rows / height,
		point["x"] * geometry.cols / width)


def to_mm(slice_index, y_px, x_px, geometry):
	return np.array([slice_index * geometry.slice_spacing_mm,
		y_px * geometry.row_spacing_mm,
		x_px * geometry.col_spacing_mm])


def from_mm(point_mm, geometry):
	return (point_mm[0] / geometry.slice_spacing_mm,
		point_mm[1] / geometry.row_spacing_mm,
		point_mm[2] / geometry.col_spacing_mm)


def landmark_consensus(model_points, geometry, min_peak=0.0):
	"""model_points: {model: szczyt}. Zwraca (wiersz konsensusu, {model: metryki modelu}).

	Modele ze stałą heatmapą albo szczytem < min_peak nie głosują.
	Odległość modelu od konsensusu liczona jest też względem mediany POZOSTAŁYCH modeli
	(leave-one-out), żeby model nie przyciągał konsensusu do siebie."""
	valid = {m: p for m, p in model_points.items() if not p["constant"] and p["peak"] >= min_peak}
	mm = {m: to_mm(*to_original_pixels(p, geometry), geometry) for m, p in model_points.items()}
	per_model = {}
	if not valid:
		return {"n_models_valid": 0}, {m: {"voted": False, "dist_to_consensus_mm": np.nan,
			"dist_to_loo_consensus_mm": np.nan} for m in model_points}

	stacked = np.stack([mm[m] for m in valid])
	consensus_mm = np.median(stacked, axis=0)
	distances = np.linalg.norm(stacked - consensus_mm, axis=1)
	for m in model_points:
		voted = m in valid
		others = [mm[o] for o in valid if o != m]
		loo = np.linalg.norm(mm[m] - np.median(np.stack(others), axis=0)) if others else np.nan
		per_model[m] = {"voted": voted,
			"dist_to_consensus_mm": float(np.linalg.norm(mm[m] - consensus_mm)),
			"dist_to_loo_consensus_mm": float(loo)}

	slice_f, y_px, x_px = from_mm(consensus_mm, geometry)
	peaks = [p["peak"] for p in valid.values()]
	row = {
		"n_models_valid": len(valid),
		"consensus_slice": float(slice_f),
		"consensus_y_px": float(y_px),
		"consensus_x_px": float(x_px),
		"consensus_z_mm": float(consensus_mm[0]),
		"consensus_y_mm": float(consensus_mm[1]),
		"consensus_x_mm": float(consensus_mm[2]),
		"spread_mean_mm": float(np.mean(distances)),
		"spread_max_mm": float(np.max(distances)),
		"peak_mean": float(np.mean(peaks)),
		"peak_min": float(np.min(peaks)),
	}
	return row, per_model


def reference_distance_ranges(annotation_csv, labels, margin=0.2, quantiles=(0.01, 0.99)):
	"""Zakresy odległości między parami punktów z prawdziwych adnotacji
	(annotation_location.csv z keypoint_detection_heart: kolumny A<l>X, A<l>Y, A<l>Z w mm).
	Zwraca {(l1, l2): (min, max)} poszerzone o margin (ułamek szerokości zakresu, min. 5 mm)."""
	import pandas as pd

	df = pd.read_csv(annotation_csv)
	ranges = {}
	for a, b in itertools.combinations([str(l) for l in labels], 2):
		cols_a = [f"A{a}{axis}" for axis in "XYZ"]
		cols_b = [f"A{b}{axis}" for axis in "XYZ"]
		if not all(c in df.columns for c in cols_a + cols_b):
			continue
		pa = df[cols_a].apply(pd.to_numeric, errors="coerce").to_numpy()
		pb = df[cols_b].apply(pd.to_numeric, errors="coerce").to_numpy()
		d = np.linalg.norm(pa - pb, axis=1)
		d = d[np.isfinite(d)]
		if len(d) < 3:
			continue
		lo, hi = np.quantile(d, quantiles)
		pad = max(margin * (hi - lo), 5.0)
		ranges[(a, b)] = (float(max(lo - pad, 0.0)), float(hi + pad))
	return ranges


def plausibility_violations(consensus_mm_by_label, ranges):
	"""{etykieta: liczba naruszeń} - ile par z udziałem punktu ma odległość poza zakresem referencyjnym."""
	violations = {label: 0 for label in consensus_mm_by_label}
	pairs = {label: 0 for label in consensus_mm_by_label}
	for (a, b), (lo, hi) in ranges.items():
		if a in consensus_mm_by_label and b in consensus_mm_by_label:
			d = float(np.linalg.norm(consensus_mm_by_label[a] - consensus_mm_by_label[b]))
			pairs[a] += 1
			pairs[b] += 1
			if not lo <= d <= hi:
				violations[a] += 1
				violations[b] += 1
	return violations, pairs


def is_accepted(row, max_spread_mm, min_models):
	"""Domyślna decyzja o przyjęciu pseudo-etykiety (eksperymenty mogą przyjąć własny próg)."""
	return bool(row.get("n_models_valid", 0) >= min_models
		and row.get("spread_max_mm", np.inf) <= max_spread_mm
		and row.get("anatomical_ok", True))
