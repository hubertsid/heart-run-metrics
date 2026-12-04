"""Uruchomienie run-metrics: argumenty, czyszczenie poprzednich przebiegów, metryki, tabele Delta, MLflow.

Używane przez skrypt joba (scripts/run_metrics_job.py) i notebook (notebooks/run_metrics.py).
Każdy przebieg ZASTĘPUJE poprzednie wyniki: tabele Delta są nadpisywane, katalog latest/
i nieaktualne cache są usuwane, a pozostałości po create-dataset (tabele i pliki) - kasowane.
Runy MLflow zostają jako historia przebiegów.
"""
import os
import json
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_REFERENCE = os.path.join(REPO_ROOT, "reference", "training_predicted_landmarks.csv")
TABLES = ["landmark_metrics", "model_predictions", "classifications", "classifications_consensus", "qb_thresholds",
	"metrics_run", "plausibility", "verified_annotations"]
LEGACY_TABLES = ["pseudo_labels", "ensemble_predictions", "dataset_snapshots"]  # po create-dataset


def str2bool(value):
	return str(value).strip().lower() in ("1", "true", "yes", "y", "tak")


def build_parser():
	p = argparse.ArgumentParser(description="Ensemble metrics (S-MHA, E-MHA, E-CPV, Quantile Binning) for completed backend analyses.")
	p.add_argument("--catalog", default="workspace")
	p.add_argument("--schema", default="heart")
	p.add_argument("--data-root", default="/Volumes/workspace/heart/studies")
	p.add_argument("--models-dir", default="/Volumes/workspace/heart/models")
	p.add_argument("--models", default="m0,m1,m2,m3,m4")
	p.add_argument("--primary-model", default="m0", help="model produkcyjny backendu (S-MHA w landmark_metrics)")
	p.add_argument("--labels", default="1,2,3,4,6,7,8")
	p.add_argument("--metrics-root", default="/Volumes/workspace/heart/metrics")
	p.add_argument("--max-spread-mm", type=float, default=5.0)
	p.add_argument("--min-models", type=int, default=3)
	p.add_argument("--min-peak", type=float, default=0.0)
	p.add_argument("--reference-csv", default="auto",
		help="CSV z punktami referencyjnymi (A<l>X/Y/Z, PATIENT); 'auto' = reference/ w repo, '' = wyłączone")
	p.add_argument("--classifiers-dir", default="/Volumes/workspace/heart/models/classifier",
		help="katalog z classifier_hlhs_detection_<i>.pkl; brak katalogu = bez klasyfikacji")
	p.add_argument("--max-feature-distance", type=float, default=1.5)
	p.add_argument("--qb-bins", type=int, default=5, help="liczba przedziałów Quantile Binning (Q)")
	p.add_argument("--qb-min-samples", type=int, default=30, help="minimalna liczba badań na punkt do wyznaczenia progów")
	p.add_argument("--limit", type=int, default=0)
	p.add_argument("--cleanup", type=str2bool, default=True,
		help="usuwa wyniki poprzednich przebiegów (pliki, nieaktualne cache, tabele i pliki po create-dataset)")
	p.add_argument("--clear-cache", type=str2bool, default=False,
		help="usuwa też cache bieżących modeli - wszystkie badania liczone od nowa")
	p.add_argument("--legacy-dataset-root", default="/Volumes/workspace/heart/datasets",
		help="katalog create-dataset, z którego usuwane są cache/ i snapshots/ ('' = nie usuwaj)")
	p.add_argument("--consent-file", default="",
		help="lista study_id ze zgodą na wykorzystanie danych do badań (jeden na linię albo JSON)")
	p.add_argument("--require-consent", type=str2bool, default=True,
		help="do zbioru zweryfikowanych danych trafiają tylko badania ze zgodą (domyślnie tak)")
	p.add_argument("--verified-dataset-root", default="",
		help="katalog zbioru zweryfikowanych danych ('' = <metrics-root>/datasets/verified)")
	p.add_argument("--mlflow-experiment", default="/heart_run_metrics",
		help="Eksperyment MLflow (domyślnie /heart_run_metrics). Pusta wartość wyłącza logowanie.")
	return p


def split_list(value):
	return [v.strip() for v in str(value).split(",") if v.strip()]


def overwrite_table(spark, df, table, log=print):
	"""Nadpisuje tabelę Delta (wyniki poprzednich przebiegów są usuwane)."""
	df = df.copy()
	for column in df.columns:
		if df[column].dtype == object:
			df[column] = df[column].fillna("").astype(str)
	if df.empty:
		spark.sql(f"DROP TABLE IF EXISTS {table}")
		log(f"{table}: no rows (table dropped)")
		return
	(spark.createDataFrame(df).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table))
	log(f"{table}: {len(df)} rows (overwritten)")



def append_mlflow_ref(spark, catalog, schema, run_id, mlflow_run_id, experiment, log=print):
	"""Dopisuje wiersz do metrics_run_mlflow (tabela historii, nie nadpisywana).
	Łączy wewnętrzny run_id z MLflow run_id — pozwala na linkowanie z dashboardu."""
	df = __import__("pandas").DataFrame([{
		"run_id": run_id, "mlflow_run_id": mlflow_run_id, "mlflow_experiment": experiment,
		"created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}])
	try:
		(spark.createDataFrame(df).write.mode("append").option("mergeSchema", "true")
			.saveAsTable(f"`{catalog}`.`{schema}`.`metrics_run_mlflow`"))
		log(f"metrics_run_mlflow: +1 row (run_id={run_id}, mlflow={mlflow_run_id})")
	except Exception as e:
		log(f"metrics_run_mlflow: failed to append ({type(e).__name__}: {e}) — continuing")


def run(argv=None, spark=None, log=print):
	"""Uruchomienie pipeline'u. spark=None: bez tabel Delta (np. testy lokalne)."""
	import pandas as pd

	from .metrics import MetricsConfig, run_metrics, model_agreement, cleanup_files
	from .ensemble import SavedModelPredictor, model_fingerprint
	from .consensus import reference_distance_ranges
	from .classify import load_classifiers, FeatureReference

	args = build_parser().parse_args(argv)
	labels = split_list(args.labels)
	model_names = split_list(args.models)
	model_dirs = [os.path.join(args.models_dir, m) for m in model_names]

	missing = [d for d in model_dirs if not os.path.isdir(d)]
	if missing:
		raise FileNotFoundError(f"missing models: {missing}; upload the fold SavedModel directories to {args.models_dir}")
	if len(model_dirs) < args.min_models:
		raise ValueError(f"min_models={args.min_models}, but only {len(model_dirs)} models given")

	prefix = f"`{args.catalog}`.`{args.schema}`"
	parts = args.metrics_root.strip("/").split("/")
	if spark is not None and len(parts) >= 4 and parts[0] == "Volumes":
		spark.sql(f"CREATE VOLUME IF NOT EXISTS `{parts[1]}`.`{parts[2]}`.`{parts[3]}`")

	fingerprint = model_fingerprint(model_dirs)
	config = MetricsConfig(data_root=args.data_root, metrics_root=args.metrics_root, labels=labels,
		primary_model=args.primary_model, max_spread_mm=args.max_spread_mm, min_models=args.min_models,
		min_peak=args.min_peak, limit=args.limit, max_feature_distance=args.max_feature_distance,
		qb_bins=args.qb_bins, qb_min_samples=args.qb_min_samples,
		extra={"classifiers_dir": args.classifiers_dir, "require_consent": args.require_consent,
			"verified_dataset_root": args.verified_dataset_root})
	from .verified import load_consent
	config.extra["consent"] = load_consent(args.consent_file)
	log(f"verified dataset: consent required={args.require_consent}, studies with consent={len(config.extra['consent'])}")

	# --- czyszczenie poprzednich przebiegów ---
	if args.cleanup:
		removed = cleanup_files(config, fingerprint, clear_cache=args.clear_cache,
			legacy_roots=[args.legacy_dataset_root], log=log)
		if spark is not None:
			for name in LEGACY_TABLES:
				spark.sql(f"DROP TABLE IF EXISTS {prefix}.`{name}`")
			log(f"dropped legacy tables (if existed): {LEGACY_TABLES}")
		log(f"cleanup: removed {len(removed)} directories")

	import tensorflow as tf
	log(f"TensorFlow {tf.__version__} | GPUs: {tf.config.list_physical_devices('GPU')}")
	log(f"models: {model_names} | fingerprint: {fingerprint}")
	predictors = [SavedModelPredictor(d, labels) for d in model_dirs]

	reference_csv = DEFAULT_REFERENCE if args.reference_csv == "auto" else args.reference_csv
	reference_ranges, feature_reference = None, None
	if reference_csv:
		reference_ranges = reference_distance_ranges(reference_csv, labels)
		feature_reference = FeatureReference(reference_csv, labels)
		log(f"reference: {reference_csv} ({len(reference_ranges)} landmark pairs)")
	config.extra["reference_csv"] = reference_csv

	classifiers = load_classifiers(args.classifiers_dir) if os.path.isdir(args.classifiers_dir) else []
	log("classification: read from backend results (result/classification.json); "
		f"consensus classifiers: {[name for name, _ in classifiers] or 'none (classifications_consensus skipped)'}")

	result = run_metrics(config, predictors, fingerprint, model_names, reference_ranges, log=log,
		classifiers=classifiers, feature_reference=feature_reference)
	summary = result["summary"]
	log(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=2, default=str))
	if summary["errors"]:
		log("errors: " + json.dumps(summary["errors"], indent=2))

	if spark is not None:
		run_row = {k: (json.dumps(v, default=str) if isinstance(v, (dict, list, set)) else v) for k, v in summary.items()
}
		tables = {"landmark_metrics": result["landmark_metrics"], "model_predictions": result["model_predictions"],
			"classifications": result["classifications"], "classifications_consensus": result["classifications_consensus"],
			"qb_thresholds": result["qb_thresholds"],
			"metrics_run": pd.DataFrame([run_row]), "plausibility": result["plausibility"],
			"verified_annotations": result["verified_annotations"]}
		for name, df in tables.items():
			overwrite_table(spark, df, f"{prefix}.`{name}`", log)

	classifications = result["classifications"]
	if not classifications.empty:
		columns = [c for c in ("analysis_id", "status", "predicted_label", "hlhs_votes", "n_classifiers", "decision_mean",
			"reliable", "unreliable_reasons") if c in classifications.columns]
		log("classifications:\n" + classifications[columns].to_string(index=False))
	agreement = model_agreement(result["model_predictions"])
	if not agreement.empty:
		log("model agreement (median leave-one-out distance, mm):\n" + agreement.to_string(index=False))
	result["agreement"] = agreement

	if args.mlflow_experiment:
		import mlflow
		lm = result["landmark_metrics"]
		mlflow.set_experiment(args.mlflow_experiment)
		with mlflow.start_run(run_name=summary["run_id"]) as active_run:
			mlflow.set_tags({"kpd.step": "run_metrics", "kpd.run_id": summary["run_id"]})
			mlflow.log_params({"models": ",".join(model_names), "models_fingerprint": fingerprint,
				"primary_model": args.primary_model, **{k: v for k, v in summary["params"].items()}})
			metrics = {k: summary[k] for k in ("n_analyses", "n_new_analyses", "n_landmarks",
				"n_accepted_default", "acceptance_rate", "n_classified_hlhs", "n_classified_control",
				"n_classified_reliable", "n_classified_backend", "n_classification_missing", "n_plausibility_warnings",
				"n_verified_included")}
			for measure in ("s_mha", "e_mha", "e_cpv_mm"):
				if measure in lm.columns and lm[measure].notna().any():
					metrics[f"{measure}_median"] = float(lm[measure].median())
			mlflow.log_metrics(metrics)
			for row in agreement.itertuples():
				mlflow.log_metric(f"agreement_median_loo_mm_{row.model}", row.median_loo_dist_mm)
			mlflow.log_artifacts(summary["output_dir"], "run_metrics")
		mlflow_run_id = active_run.info.run_id
		result["mlflow_run_id"] = mlflow_run_id
		log(f"MLflow run: {args.mlflow_experiment}#{mlflow_run_id}")
		# Tabela łącząca run_id z MLflow run_id — dołączana (nie nadpisywana),
		# żeby historia przebiegów była dostępna w SQL nawet po nadpisaniu metrics_run.
		if spark is not None:
			append_mlflow_ref(spark, args.catalog, args.schema,
				summary["run_id"], mlflow_run_id, args.mlflow_experiment, log)
	return result
