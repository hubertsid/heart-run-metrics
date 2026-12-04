"""Punkt wejścia joba run-metrics (zadanie Python script na serverless).

Zależności (TensorFlow, tf_keras, pydicom, scikit-learn) pochodzą ze środowiska zdefiniowanego
w jobie (resources/run_metrics_job.yml), więc skrypt niczego nie instaluje.
Argumenty: patrz heart_metrics.job.build_parser.

Na Databricks brak sesji Spark kończy job błędem - bez niej tabele Delta nie powstałyby,
a przebieg wyglądałby na udany. Lokalnie (bez Databricks) tabele są pomijane.
"""
import os
import sys

try:
	_here = os.path.dirname(os.path.abspath(__file__))
except NameError:  # np. uruchomienie bez __file__
	_here = os.path.dirname(os.path.abspath(sys.argv[0]))
_src = os.path.join(os.path.dirname(_here), "src")
if _src not in sys.path:
	sys.path.insert(0, _src)

from heart_metrics.job import run


def on_databricks():
	return bool(os.environ.get("DATABRICKS_RUNTIME_VERSION"))


def get_spark():
	"""Sesja Spark: aktywna, nowa przez SparkSession albo przez Databricks Connect (serverless)."""
	errors = []
	try:
		from pyspark.sql import SparkSession
		spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()
		if spark is not None:
			return spark, errors
	except Exception as e:
		errors.append(f"pyspark: {type(e).__name__}: {e}")
	try:
		from databricks.connect import DatabricksSession
		return DatabricksSession.builder.getOrCreate(), errors
	except Exception as e:
		errors.append(f"databricks.connect: {type(e).__name__}: {e}")
	return None, errors


def main(argv=None):
	spark, errors = get_spark()
	if spark is None:
		if on_databricks():
			raise RuntimeError("Spark session not available on Databricks - Delta tables cannot be written. "
				f"Attempts: {errors}")
		print(f"Spark not available locally ({errors}); Delta tables will be skipped")
	else:
		print(f"Spark session: {type(spark).__module__}.{type(spark).__name__} - Delta tables enabled")
	result = run(argv, spark=spark)
	summary = result["summary"]
	print(f"run: {summary['run_id']} | analyses: {summary['n_analyses']} | landmarks: {summary['n_landmarks']} | "
		f"accepted: {summary['n_accepted_default']} | errors: {len(summary['errors'])}")


if __name__ == "__main__":
	main()
