# Databricks notebook source
# MAGIC %md
# MAGIC # run-metrics (uruchomienie ręczne)
# MAGIC
# MAGIC Ta sama logika co job (`scripts/run_metrics_job.py`, `heart_metrics.job`). Cykliczne uruchomienia robi job.
# MAGIC Każdy przebieg **zastępuje** poprzednie wyniki (tabele nadpisywane, stare pliki i tabele po create-dataset usuwane).
# MAGIC
# MAGIC **Środowisko notebooka:** w panelu *Environment* (po prawej) dodaj raz zależności: `tensorflow`, `tf_keras`, `pydicom`, `scikit-learn`.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "heart")
dbutils.widgets.text("data_root", "/Volumes/workspace/heart/studies")
dbutils.widgets.text("models_dir", "/Volumes/workspace/heart/models")
dbutils.widgets.text("models", "m0,m1,m2,m3,m4")
dbutils.widgets.text("primary_model", "m0")
dbutils.widgets.text("labels", "1,2,3,4,6,7,8")
dbutils.widgets.text("metrics_root", "/Volumes/workspace/heart/metrics")
dbutils.widgets.text("max_spread_mm", "5.0")
dbutils.widgets.text("reference_csv", "auto")
dbutils.widgets.text("classifiers_dir", "/Volumes/workspace/heart/models/classifier")
dbutils.widgets.text("qb_bins", "5")
dbutils.widgets.text("qb_min_samples", "30")
dbutils.widgets.dropdown("cleanup", "true", ["true", "false"])
dbutils.widgets.dropdown("clear_cache", "false", ["true", "false"])
dbutils.widgets.text("legacy_dataset_root", "/Volumes/workspace/heart/datasets")
dbutils.widgets.text("mlflow_experiment", "/heart_run_metrics")

# COMMAND ----------

import os
import sys

SRC_DIR = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from heart_metrics.job import run

names = ["catalog", "schema", "data_root", "models_dir", "models", "primary_model", "labels", "metrics_root",
         "max_spread_mm", "reference_csv", "classifiers_dir", "qb_bins", "qb_min_samples", "cleanup",
         "clear_cache", "legacy_dataset_root", "mlflow_experiment"]
argv = []
for name in names:
    argv += [f"--{name.replace('_', '-')}", dbutils.widgets.get(name).strip()]

result = run(argv, spark=spark)

# COMMAND ----------

def show(df, columns=None, name=""):
    # display() nie obsługuje pustych tabel (CANNOT_INFER_EMPTY_SCHEMA)
    if df is None or df.empty:
        print(f"{name}: brak wierszy")
        return
    display(df[[c for c in columns if c in df.columns]] if columns else df)

show(result["landmark_metrics"], ["analysis_id", "landmark", "s_mha", "e_mha", "e_cpv_mm",
                                  "s_mha_bin", "e_mha_bin", "e_cpv_mm_bin", "accepted_default"], "landmark_metrics")
show(result["agreement"], name="agreement")
show(result["classifications"], name="classifications")
