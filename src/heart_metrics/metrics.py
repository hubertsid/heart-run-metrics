"""run-metrics: metryki zespołu modeli dla ukończonych analiz backendu.

1. Znajduje ukończone analizy (result/manifest.json + input.npy).
2. Dla analiz bez cache uruchamia każdy model na input.npy (to samo wejście co produkcja)
   i zapisuje szczyty heatmap każdego modelu oraz szczyt uśrednionej heatmapy (E-MHA)
   do <metrics_root>/cache/<odcisk_modeli>-v<wersja>/<analysis_id>.json.
3. Liczy dla każdego punktu: konsensus (mediana) i rozrzut, S-MHA, E-MHA, E-CPV,
   wiarygodność anatomiczną, kandydaturę na pseudo-etykietę, przedziały Quantile Binning
   (bez kalibracji) oraz klasyfikację HLHS / kontrola.
4. Zapisuje wyniki bieżącego przebiegu do <metrics_root>/latest/ (poprzednie są usuwane)
   i zwraca tabele do nadpisania w Delta.

Dane osobowe nie są odczytywane ani zapisywane - tylko study_id / analysis_id.
"""
import os
import json
import glob
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .discovery import find_completed_analyses, read_geometry, Geometry
from .ensemble import predict_analysis
from .consensus import (landmark_consensus, plausibility_violations, is_accepted,
	to_original_pixels, to_mm)
from .verified import collect, training_table
from .uncertainty import mha_uncertainty, e_cpv
from .quantiles import quantile_binning
from .classify import classify_snapshot

ALGORITHM_VERSION = "2"  # v2: cache zawiera też szczyt uśrednionej heatmapy (E-MHA)
UNCERTAINTY_MEASURES = ["s_mha", "e_mha", "e_cpv_mm"]


@dataclass
class MetricsConfig:
	data_root: str
	metrics_root: str
	labels: list
	primary_model: str = "m0"     # model produkcyjny backendu (S-MHA w landmark_metrics)
	max_spread_mm: float = 5.0
	min_models: int = 3
	min_peak: float = 0.0
	limit: int = 0                # 0 = bez limitu nowych analiz w jednym uruchomieniu
	max_feature_distance: float = 1.5
	qb_bins: int = 5
	qb_min_samples: int = 30
	extra: dict = field(default_factory=dict)


# --- zapis plików (Volumes nie wspierają zapisów niesekwencyjnych) ---

def write_json(path, data):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	fd, tmp = tempfile.mkstemp(suffix=".json")
	with os.fdopen(fd, "w") as f:
		json.dump(data, f, indent=2, default=str)
	shutil.copyfile(tmp, path)
	os.remove(tmp)


def write_csv(path, df):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	fd, tmp = tempfile.mkstemp(suffix=".csv")
	os.close(fd)
	df.to_csv(tmp, index=False)
	shutil.copyfile(tmp, path)
	os.remove(tmp)


def read_cache(path):
	try:
		with open(path) as f:
			data = json.load(f)
		return data if "ensemble" in data else None
	except (OSError, json.JSONDecodeError):
		return None  # brak, przerwany zapis albo stary format -> policz ponownie


def cache_dir_for(config, fingerprint):
	return os.path.join(config.metrics_root, "cache", f"{fingerprint}-v{ALGORITHM_VERSION}")


# --- czyszczenie poprzednich przebiegów ---

def cleanup_files(config, fingerprint, clear_cache=False, legacy_roots=(), log=print):
	"""Usuwa wyniki poprzednich przebiegów z plików:
	- <metrics_root>/latest/ (poprzednie wyniki),
	- cache innych zestawów modeli / starszych wersji algorytmu (zawsze),
	- cały cache bieżących modeli, gdy clear_cache=True (wymusza ponowne liczenie wszystkiego),
	- katalogi cache/ i snapshots/ po create-dataset w legacy_roots.
	Zwraca listę usuniętych ścieżek."""
	removed = []

	def rm(path):
		if os.path.isdir(path):
			shutil.rmtree(path)
			removed.append(path)
			log(f"removed {path}")

	rm(os.path.join(config.metrics_root, "latest"))
	current = cache_dir_for(config, fingerprint)
	for path in glob.glob(os.path.join(config.metrics_root, "cache", "*")):
		if os.path.normpath(path) != os.path.normpath(current) or clear_cache:
			rm(path)
	for root in legacy_roots:
		if root and os.path.normpath(root) != os.path.normpath(config.metrics_root):
			rm(os.path.join(root, "cache"))
			rm(os.path.join(root, "snapshots"))
	return removed


# --- predykcja z cache ---

def update_cache(config, predictors, fingerprint, log=print):
	cache_dir = cache_dir_for(config, fingerprint)
	analyses = find_completed_analyses(config.data_root)
	missing = [a for a in analyses if read_cache(os.path.join(cache_dir, f"{a.analysis_id}.json")) is None]
	if config.limit:
		missing = missing[:config.limit]
	log(f"completed analyses: {len(analyses)}, to predict: {len(missing)}")
	errors = []
	for i, analysis in enumerate(missing, 1):
		try:
			x = np.load(analysis.input_path).astype(np.float32)
			geometry = read_geometry(analysis)
			per_model, ensemble = predict_analysis(predictors, x, config.labels)
			write_json(os.path.join(cache_dir, f"{analysis.analysis_id}.json"), {
				"study_id": analysis.study_id, "analysis_id": analysis.analysis_id,
				"geometry": asdict(geometry), "input_shape": list(x.shape),
				"models": per_model, "ensemble": ensemble,
				"predicted_at": datetime.now(timezone.utc).isoformat()})
			log(f"[{i}/{len(missing)}] {analysis.analysis_id}: ok")
		except Exception as e:  # jedna zła analiza nie zatrzymuje przebiegu
			errors.append({"analysis_id": analysis.analysis_id, "error": f"{type(e).__name__}: {e}"})
			log(f"[{i}/{len(missing)}] {analysis.analysis_id}: {type(e).__name__}: {e}")
	return analyses, cache_dir, len(missing) - len(errors), errors


# --- metryki ---

def point_mm(point, geometry):
	return to_mm(*to_original_pixels(point, geometry), geometry)


def assemble(config, cache_dir, analyses, reference_ranges=None, log=print):
	"""Zwraca (landmark_metrics, model_predictions, geometries)."""
	label_rows, model_rows, geometries = [], [], {}
	for analysis in analyses:
		cached = read_cache(os.path.join(cache_dir, f"{analysis.analysis_id}.json"))
		if cached is None:
			continue
		geometry = Geometry(**cached["geometry"])
		geometries[analysis.analysis_id] = geometry
		if not geometry.spacing_from_manifest:
			log(f"  geometry: {analysis.analysis_id}: slice_spacing computed from DICOM positions "
				f"(manifest has no geometry — backend update recommended)")
		if not geometry.spacing_uniform:
			log(f"  WARNING: {analysis.analysis_id}: non-uniform slice spacing "
				f"(max deviation {geometry.spacing_max_deviation_mm:.2f} mm from "
				f"{geometry.slice_spacing_mm:.2f} mm median); "
				f"classification and E-CPV may be inaccurate")
		rows_by_label = {}
		for label in [str(l) for l in config.labels]:
			model_points = {m: pts[label] for m, pts in cached["models"].items() if label in pts}
			row, per_model = landmark_consensus(model_points, geometry, min_peak=config.min_peak)
			row = {"study_id": analysis.study_id, "analysis_id": analysis.analysis_id,
				"landmark": label, "n_models": len(model_points), **row}

			# S-MHA modelu produkcyjnego
			primary = model_points.get(config.primary_model)
			row["s_mha_model"] = config.primary_model if primary else ""
			if primary:
				primary_mm = point_mm(primary, geometry)
				row.update({"primary_z_mm": primary_mm[0], "primary_y_mm": primary_mm[1], "primary_x_mm": primary_mm[2]})
			row["s_mha_peak"] = float(primary["peak"]) if primary else np.nan
			row["s_mha"] = mha_uncertainty(primary["peak"]) if primary else np.nan

			# E-MHA: punkt i aktywacja z maksimum uśrednionej heatmapy
			ens = cached["ensemble"].get(label)
			if ens:
				slice_f, y_px, x_px = to_original_pixels(ens, geometry)
				ens_mm = to_mm(slice_f, y_px, x_px, geometry)
				row.update({"e_mha_peak": float(ens["peak"]), "e_mha": mha_uncertainty(ens["peak"]),
					"e_mha_slice": slice_f, "e_mha_y_px": y_px, "e_mha_x_px": x_px,
					"e_mha_z_mm": ens_mm[0], "e_mha_y_mm": ens_mm[1], "e_mha_x_mm": ens_mm[2]})

			# E-CPV: rozrzut punktów modeli wokół ich średniej (wszystkie modele, jak w artykule)
			if model_points:
				mean_mm, cpv = e_cpv([point_mm(p, geometry) for p in model_points.values()])
				row.update({"e_cpv_mm": cpv, "e_cpv_z_mm": mean_mm[0], "e_cpv_y_mm": mean_mm[1],
					"e_cpv_x_mm": mean_mm[2]})
			rows_by_label[label] = row

			for model, metrics in per_model.items():
				p = model_points[model]
				model_rows.append({"study_id": analysis.study_id, "analysis_id": analysis.analysis_id,
					"landmark": label, "model": model, "heatmap_z": p["z"], "heatmap_y": p["y"],
					"heatmap_x": p["x"], "peak": p["peak"], "s_mha": mha_uncertainty(p["peak"]),
					"constant_heatmap": p["constant"], **metrics})

		# wiarygodność anatomiczna konsensusu: punkt odrzucany, gdy łamie ponad połowę swoich par
		consensus_mm = {l: np.array([r["consensus_z_mm"], r["consensus_y_mm"], r["consensus_x_mm"]])
			for l, r in rows_by_label.items() if r.get("n_models_valid", 0) > 0}
		violations, pairs = plausibility_violations(consensus_mm, reference_ranges or {})
		for label, row in rows_by_label.items():
			checked = bool(reference_ranges) and pairs.get(label, 0) > 0
			row["anatomical_checked"] = checked
			row["anatomical_violations"] = int(violations.get(label, 0))
			row["anatomical_ok"] = (not checked) or violations[label] * 2 <= pairs[label]
			if row.get("n_models_valid", 0) > 0:
				z = int(round(row["consensus_slice"]))
				row["dicom_file"] = Path(os.path.relpath(analysis.slice_path(z), config.data_root)).as_posix()
			row["accepted_default"] = is_accepted(row, config.max_spread_mm, config.min_models)
			label_rows.append(row)
	return pd.DataFrame(label_rows), pd.DataFrame(model_rows), geometries


def run_metrics(config, predictors, fingerprint, model_names, reference_ranges=None, log=print,
		classifiers=None, feature_reference=None):
	"""Zwraca słownik z tabelami bieżącego przebiegu i podsumowaniem."""
	analyses, cache_dir, n_new, errors = update_cache(config, predictors, fingerprint, log)
	landmark_metrics, model_predictions, geometries = assemble(config, cache_dir, analyses, reference_ranges, log=log)

	thresholds = pd.DataFrame()
	if not landmark_metrics.empty:
		landmark_metrics, thresholds = quantile_binning(landmark_metrics, UNCERTAINTY_MEASURES,
			q=config.qb_bins, min_samples=config.qb_min_samples)
	plausibility = plausibility_table(landmark_metrics, config.labels)
	# Classification comes from heart-backend (result/classification.json); run-metrics only records it.
	classifications = backend_classifications(analyses, plausibility)
	# Optional: classification of the 5-model consensus, only if SVM files are given (--classifiers-dir).
	consensus_classifications = classify_snapshot(landmark_metrics, geometries, config.labels, classifiers or [],
		feature_reference, config.max_feature_distance)
	consensus_classifications = apply_plausibility(consensus_classifications, plausibility)

	# physician-verified landmarks -> dataset for future retraining
	analyses_by_id = {a.analysis_id: a for a in analyses}
	verified, verified_excluded = collect(list(analyses_by_id.values()), geometries, config.labels,
		config.extra.get("consent", set()), config.extra.get("require_consent", True))

	created = datetime.now(timezone.utc)
	run_id = f"run_{created.strftime('%Y%m%dT%H%M%SZ')}_{fingerprint[:8]}"
	for df in (landmark_metrics, model_predictions, classifications, consensus_classifications, thresholds,
			plausibility, verified):
		if not df.empty:
			df.insert(0, "run_id", run_id)

	n_candidates = int(len(landmark_metrics))
	n_accepted = int(landmark_metrics["accepted_default"].sum()) if n_candidates else 0
	labels_col = classifications.get("predicted_label", pd.Series(dtype=str))
	n_backend_classified = int((classifications.get("status", pd.Series(dtype=str)) == "complete").sum())
	qb_status = (thresholds.groupby("measure")["status"].agg(lambda s: "ok" if (s == "ok").all() else
		("partial" if (s == "ok").any() else "insufficient_data")).to_dict() if not thresholds.empty else {})
	summary = {
		"run_id": run_id,
		"created_at": created.isoformat(),
		"algorithm_version": ALGORITHM_VERSION,
		"models": model_names,
		"models_fingerprint": fingerprint,
		"primary_model": config.primary_model,
		"labels": [str(l) for l in config.labels],
		"n_analyses": int(landmark_metrics["analysis_id"].nunique()) if n_candidates else 0,
		"n_new_analyses": n_new,
		"n_landmarks": n_candidates,
		"n_accepted_default": n_accepted,
		"acceptance_rate": (n_accepted / n_candidates) if n_candidates else 0.0,
		"n_classifiers": len(classifiers or []),
		"classification_source": "backend",
		"n_classified_backend": n_backend_classified,
		"n_classification_missing": int((classifications.get("status", pd.Series(dtype=str)) == "missing").sum()),
		"n_classified_hlhs": int((labels_col == "HLHS").sum()),
		"n_classified_control": int((labels_col == "control").sum()),
		"n_classified_reliable": int(classifications.get("reliable", pd.Series(dtype=bool)).fillna(False).sum()),
		"qb_status": qb_status,
		"n_plausibility_warnings": int((plausibility.get("plausibility_state", pd.Series(dtype=str))
			.isin(["warning", "strong"]) & (plausibility.get("source", pd.Series(dtype=str)) == "consensus")).sum()),
		"n_verified_included": int(verified["analysis_id"].nunique()) if not verified.empty else 0,
		"verified_excluded": (verified_excluded["reason"].value_counts().to_dict() if not verified_excluded.empty else {}),
		"params": {"max_spread_mm": config.max_spread_mm, "min_models": config.min_models,
			"min_peak": config.min_peak, "qb_bins": config.qb_bins, "qb_min_samples": config.qb_min_samples,
			"anatomical_reference": bool(reference_ranges),
			**{k: v for k, v in config.extra.items() if k != "consent"},
			"n_studies_with_consent": len(config.extra.get("consent", ()))},
		"errors": errors,
	}
	latest_dir = os.path.join(config.metrics_root, "latest")
	write_csv(os.path.join(latest_dir, "landmark_metrics.csv"), landmark_metrics)
	write_csv(os.path.join(latest_dir, "model_predictions.csv"), model_predictions)
	write_csv(os.path.join(latest_dir, "qb_thresholds.csv"), thresholds)
	if not classifications.empty:
		write_csv(os.path.join(latest_dir, "classifications.csv"), classifications)
	if not consensus_classifications.empty:
		write_csv(os.path.join(latest_dir, "classifications_consensus.csv"), consensus_classifications)
	write_csv(os.path.join(latest_dir, "plausibility.csv"), plausibility)
	dataset_dir = config.extra.get("verified_dataset_root") or os.path.join(config.metrics_root, "datasets", "verified")
	write_csv(os.path.join(dataset_dir, "verified_annotations.csv"), verified)
	write_csv(os.path.join(dataset_dir, "annotation_location_verified.csv"), training_table(verified, config.labels))
	write_csv(os.path.join(dataset_dir, "excluded.csv"), verified_excluded)
	write_json(os.path.join(latest_dir, "manifest.json"), summary)  # zapisywany jako ostatni
	summary["output_dir"] = latest_dir
	return {"summary": summary, "landmark_metrics": landmark_metrics, "model_predictions": model_predictions,
		"classifications": classifications, "classifications_consensus": consensus_classifications,
		"qb_thresholds": thresholds, "plausibility": plausibility,
		"verified_annotations": verified, "verified_excluded": verified_excluded}


def model_agreement(model_predictions):
	"""Ranking modeli po zgodności z pozostałymi (mediana odległości od konsensusu leave-one-out)."""
	if model_predictions.empty:
		return pd.DataFrame()
	g = model_predictions.groupby("model")["dist_to_loo_consensus_mm"]
	return (pd.DataFrame({"median_loo_dist_mm": g.median(), "mean_loo_dist_mm": g.mean(), "n": g.count()})
		.sort_values("median_loo_dist_mm").reset_index())


def plausibility_table(landmark_metrics, labels):
	"""Same statistical check as heartsystem-web, for the consensus points and the production model's points."""
	from .plausibility import check
	rows = []
	if landmark_metrics.empty:
		return pd.DataFrame(rows)
	for analysis_id, group in landmark_metrics.groupby("analysis_id", sort=False):
		for source, prefix in (("consensus", "consensus"), ("primary", "primary")):
			columns = [f"{prefix}_{a}_mm" for a in ("x", "y", "z")]
			points = {}
			if all(c in group.columns for c in columns):
				for r in group.itertuples():
					values = [getattr(r, c) for c in columns]
					if all(v is not None and np.isfinite(v) for v in values):
						points[str(r.landmark)] = values
			rows.append({"study_id": group["study_id"].iloc[0], "analysis_id": analysis_id, "source": source,
				**check(points)})
	return pd.DataFrame(rows)


def apply_plausibility(classifications, plausibility):
	"""Classification on an unusual point configuration is not reliable (same rule as in the web app)."""
	if classifications.empty or plausibility.empty:
		return classifications
	states = plausibility[plausibility["source"] == "consensus"].set_index("analysis_id")["plausibility_state"]
	classifications = classifications.copy()
	classifications["plausibility_state"] = classifications["analysis_id"].map(states).fillna("unavailable")
	unusual = classifications["plausibility_state"].isin(["warning", "strong"])
	classifications.loc[unusual, "reliable"] = False
	classifications.loc[unusual, "unreliable_reasons"] = classifications.loc[unusual].apply(
		lambda r: ";".join(filter(None, [str(r.get("unreliable_reasons") or ""), f"plausibility={r['plausibility_state']}"])),
		axis=1)
	return classifications


def backend_classifications(analyses, plausibility):
	"""One row per completed analysis: the backend's classification + plausibility of the production points."""
	from .backend_classification import read_backend_classification, reliability
	rows = [read_backend_classification(a) for a in analyses]
	if not rows:
		return pd.DataFrame()
	df = pd.DataFrame(rows)
	if not plausibility.empty:
		states = plausibility[plausibility["source"] == "primary"].set_index("analysis_id")["plausibility_state"]
		df["plausibility_state"] = df["analysis_id"].map(states).fillna("unavailable")
	else:
		df["plausibility_state"] = "unavailable"
	flags = df.apply(lambda r: reliability(r.to_dict()), axis=1)
	df["reliable"] = [f[0] for f in flags]
	df["unreliable_reasons"] = [f[1] for f in flags]
	return df
