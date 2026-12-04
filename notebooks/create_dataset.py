# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # create-dataset (uruchomienie ręczne)
# MAGIC
# MAGIC Ta sama logika co job (`scripts/create_dataset_job.py`, `heart_dataset.job`). Cykliczne uruchomienia robi job.
# MAGIC
# MAGIC **Środowisko notebooka:** w panelu *Environment* (po prawej) dodaj raz zależności: `tensorflow`, `tf_keras`, `pydicom`.
# MAGIC Notebook ich nie instaluje.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "heart")
dbutils.widgets.text("data_root", "/Volumes/workspace/heart/studies")
dbutils.widgets.text("models_dir", "/Volumes/workspace/heart/models")
dbutils.widgets.text("models", "m0,m1,m2,m3,m4")
dbutils.widgets.text("labels", "1,2,3,4,6,7,8")
dbutils.widgets.text("dataset_root", "/Volumes/workspace/heart/datasets")
dbutils.widgets.text("max_spread_mm", "5.0")
dbutils.widgets.text("min_models", "3")
dbutils.widgets.text("min_peak", "0.0")
dbutils.widgets.text("reference_csv", "")
dbutils.widgets.text("limit", "0")
dbutils.widgets.text("mlflow_experiment", "")

# COMMAND ----------

import os
import sys

SRC_DIR = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from heart_dataset.job import run

names = ["catalog", "schema", "data_root", "models_dir", "models", "labels", "dataset_root",
         "max_spread_mm", "min_models", "min_peak", "reference_csv", "limit", "mlflow_experiment"]
argv = []
for name in names:
    argv += [f"--{name.replace('_', '-')}", dbutils.widgets.get(name).strip()]

result = run(argv, spark=spark)

# COMMAND ----------

display(result["agreement"])
display(result["pseudo_labels"])

# COMMAND ----------

pip install pydicom

# COMMAND ----------

import os
import numpy as np
import pydicom
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# --- ustawienia ---
CATALOG, SCHEMA = "workspace", "heart"
DATA_ROOT = "/Volumes/workspace/heart/studies"
SNAPSHOT_ID = None        # None = najnowszy snapshot
MAX_ANALYSES = 3          # ile badań pokazać
ONLY_ACCEPTED = False     # True = tylko przyjęte pseudo-etykiety

NAMES = {"1": "Zastawka aortalna", "2": "Odejście t. szyjnej wspólnej", "3": "Cieśń aorty",
         "4": "Aorta zstępująca (przepona)", "6": "Zastawka trójdzielna",
         "7": "Zastawka mitralna", "8": "Koniuszek RV"}

table = f"`{CATALOG}`.`{SCHEMA}`.`pseudo_labels`"
if SNAPSHOT_ID is None:
    SNAPSHOT_ID = spark.sql(f"SELECT max(snapshot_id) AS s FROM {table}").first()["s"]
df = spark.table(table).where(f"snapshot_id = '{SNAPSHOT_ID}'").toPandas()
if ONLY_ACCEPTED:
    df = df[df["accepted_default"]]
df = df[df["n_models_valid"] > 0]
print(f"snapshot: {SNAPSHOT_ID} | punkty: {len(df)} | przyjęte: {int(df['accepted_default'].sum())}")

def load_slice(rel_path):
    ds = pydicom.dcmread(os.path.join(DATA_ROOT, rel_path))
    img = ds.pixel_array.astype(np.float32)
    lo, hi = np.percentile(img, [1, 99])          # proste okno intensywności
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1), [float(v) for v in ds.PixelSpacing]

for analysis_id in df["analysis_id"].drop_duplicates()[:MAX_ANALYSES]:
    rows = df[df["analysis_id"] == analysis_id].sort_values("landmark", key=lambda s: s.astype(int))
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.8), squeeze=False)
    for ax, (_, r) in zip(axes[0], rows.iterrows()):
        img, (row_mm, col_mm) = load_slice(r["dicom_file"])
        color = "lime" if r["accepted_default"] else "red"
        ax.imshow(img, cmap="gray")
        ax.plot(r["consensus_x_px"], r["consensus_y_px"], "+", color=color, markersize=14, markeredgewidth=2)
        radius_px = r["spread_max_mm"] / col_mm   # rozrzut modeli przeliczony na piksele
        ax.add_patch(Circle((r["consensus_x_px"], r["consensus_y_px"]), max(radius_px, 2),
                            fill=False, color=color, linewidth=1.2))
        ax.set_title(f"L{r['landmark']} {NAMES.get(str(r['landmark']), '')}\n"
                     f"warstwa {int(round(r['consensus_slice']))} | rozrzut {r['spread_max_mm']:.1f} mm",
                     fontsize=8, color=color)
        ax.axis("off")
    fig.suptitle(f"badanie {rows.iloc[0]['study_id']} / analiza {analysis_id}", fontsize=10)
    plt.tight_layout()
    plt.show()