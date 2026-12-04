"""Punkt wejścia joba (zadanie Python script na serverless).

Zależności (TensorFlow, pydicom, MLflow) pochodzą ze środowiska zdefiniowanego w jobie
(resources/create_dataset_job.yml), więc skrypt niczego nie instaluje.
Argumenty: patrz heart_dataset.job.build_parser.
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

from heart_dataset.job import run


def main(argv=None):
	spark = None
	try:
		from pyspark.sql import SparkSession
		spark = SparkSession.builder.getOrCreate()
	except Exception as e:  # lokalnie bez Sparka: tylko pliki snapshotu, bez tabel Delta
		print(f"Spark not available ({type(e).__name__}); Delta tables will be skipped")
	result = run(argv, spark=spark)
	summary = result["summary"]
	print(f"snapshot: {summary['snapshot_id']} | candidates: {summary['n_candidates']} | "
		f"accepted: {summary['n_accepted_default']} | errors: {len(summary['errors'])}")


if __name__ == "__main__":
	main()
