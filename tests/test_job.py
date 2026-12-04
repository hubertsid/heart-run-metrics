"""Uruchomienie joba end-to-end: prawdziwe modele SavedModel (TF), atrapa Sparka. Pomijane bez TensorFlow."""
import os
import subprocess
import sys

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from heart_metrics.job import run
from conftest import make_analysis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def export_model(path, shift):
	"""Model 3 wyjść (out_L1..out_L3) z wejścia (34, 8, 8, 1); szczyt heatmapy zależny od shift."""
	import keras
	inp = keras.Input((34, 8, 8, 1))
	outs = []
	for i, label in enumerate(["1", "2", "3"]):
		target = np.zeros((1, 34, 8, 8, 1), dtype=np.float32)
		target[0, 5 + i, 2 + shift, 3, 0] = 1.0
		const = keras.layers.Lambda(lambda t, c=target: t * 0 + c, name=f"out_L{label}")(inp)
		outs.append(const)
	model = keras.Model(inp, outs)
	model.export(path) if hasattr(model, "export") else model.save(path)


class FakeSpark:
	def __init__(self):
		self.sql_calls, self.tables, self.modes = [], {}, {}

	def sql(self, query):
		self.sql_calls.append(query)

	def createDataFrame(self, df):
		spark = self

		class Writer:
			def mode(self, m):
				self._mode = m
				return self
			def option(self, k, v): return self
			def saveAsTable(self, name):
				spark.tables[name] = len(df)
				spark.modes[name] = self._mode

		class Frame:
			write = Writer()
		return Frame()


@pytest.fixture
def setup(tmp_path):
	data_root = tmp_path / "studies"
	make_analysis(data_root, "s1", "a1")
	models_dir = tmp_path / "models"
	for name, shift in [("m0", 0), ("m1", 0), ("m2", 0), ("m3", 4)]:
		export_model(str(models_dir / name), shift)
	return data_root, models_dir, tmp_path / "datasets"


def args(data_root, models_dir, metrics_root, models="m0,m1,m2,m3"):
	return ["--data-root", str(data_root), "--models-dir", str(models_dir), "--models", models,
		"--labels", "1,2,3", "--metrics-root", str(metrics_root), "--max-spread-mm", "5",
		"--legacy-dataset-root", "", "--qb-min-samples", "1", "--mlflow-experiment", ""]


def test_run_with_spark_overwrites_tables_and_drops_legacy(setup):
	spark = FakeSpark()
	result = run(args(*setup), spark=spark, log=lambda *_: None)
	s = result["summary"]
	assert s["n_analyses"] == 1 and s["n_landmarks"] == 3 and not s["errors"]
	p = "`workspace`.`heart`."
	
	
	assert spark.tables == {
		f"{p}`landmark_metrics`": 3,
		f"{p}`model_predictions`": 12,
		f"{p}`qb_thresholds`": 45,
		f"{p}`metrics_run`": 1,
		f"{p}`classifications`": 1,
		f"{p}`plausibility`": 2,
	}

	
	assert set(spark.modes.values()) == {"overwrite"}
	dropped = [q for q in spark.sql_calls if q.startswith("DROP TABLE")]
	for legacy in ("pseudo_labels", "ensemble_predictions", "dataset_snapshots"):
		assert any(legacy in q for q in dropped)
	assert any("classifications" in q for q in dropped)  # brak klasyfikatorów -> pusta tabela usunięta
	assert result["agreement"].iloc[-1]["model"] == "m3"
	lm = result["landmark_metrics"]
	assert lm["n_models_valid"].tolist() == [4, 4, 4]
	assert lm[["s_mha", "e_mha", "e_cpv_mm"]].notna().all().all()


def test_second_run_replaces_results(setup):
	spark = FakeSpark()
	run(args(*setup), spark=spark, log=lambda *_: None)
	first = spark.tables.copy()
	run(args(*setup), spark=spark, log=lambda *_: None)
	assert spark.tables == first  # nadpisane, nie dopisane


def test_missing_models_fail_fast(setup):
	with pytest.raises(FileNotFoundError, match="m9"):
		run(args(*setup, models="m0,m9"), log=lambda *_: None)


def test_script_entrypoint_runs_without_spark(setup):
	env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONPATH": ""}
	proc = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_metrics_job.py"), *args(*setup)],
		capture_output=True, text=True, env=env, timeout=300)
	assert proc.returncode == 0, proc.stderr[-2000:]
	assert "landmarks: 3" in proc.stdout


def test_script_fails_without_spark_on_databricks(setup):
	env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONPATH": "", "DATABRICKS_RUNTIME_VERSION": "client.4.0"}
	proc = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_metrics_job.py"), *args(*setup)],
		capture_output=True, text=True, env=env, timeout=300)
	assert proc.returncode != 0 and "Spark session not available" in proc.stderr


def test_mlflow_run_id_captured_and_appended(setup):
    """MLflow run_id trafia do result i do tabeli metrics_run_mlflow (append, nie overwrite)."""
    import unittest.mock as mock
    spark = FakeSpark()
    fake_run_id = "abc123def456"
    with mock.patch("mlflow.set_experiment"), \
         mock.patch("mlflow.start_run") as mock_run, \
         mock.patch("mlflow.set_tags"), \
         mock.patch("mlflow.log_params"), \
         mock.patch("mlflow.log_metrics"), \
         mock.patch("mlflow.log_metric"), \
         mock.patch("mlflow.log_artifacts"):
        mock_run.return_value.__enter__ = lambda s: mock.Mock(info=mock.Mock(run_id=fake_run_id))
        mock_run.return_value.__exit__ = mock.Mock(return_value=False)
        result = run([*args(*setup), "--mlflow-experiment", "/test/exp"], spark=spark, log=lambda *_: None)
    assert result.get("mlflow_run_id") == fake_run_id
    assert "`workspace`.`heart`.`metrics_run_mlflow`" in spark.tables
    # metrics_run_mlflow jest dopisywana (mode append), a nie nadpisywana
    assert spark.modes.get("`workspace`.`heart`.`metrics_run_mlflow`") == "append"
