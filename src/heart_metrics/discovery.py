"""Wyszukiwanie ukończonych analiz backendu i odczyt geometrii serii.

Układ danych backendu (heart-backend):
  <data_root>/studies/<study_id>/analyses/<analysis_id>/
      input.npy                 tensor (1, 34, 256, 256, 1) po preprocessingu
      result/manifest.json      znacznik ukończenia; może zawierać pole geometry
                                z odstępem zapisanym przez backend
      result/dicom/slice_0000.dcm ...  kopie wybranych przekrojów (mogą być przerzedzone)

Kolejność priorytetów dla odstępu między warstwami:
  1. manifest.json["geometry"]["slice_spacing_mm"]  — zapisane przez backend (jedno źródło)
  2. różnice ImagePositionPatient kolejnych przekrojów z result/dicom/  — zawsze obliczane
     z faktycznych pozycji, poprawne dla serii ciągłych i przerzedzonych
  3. SpacingBetweenSlices / SliceThickness z nagłówka DICOM  — ostateczny fallback,
     może być błędny przy przerzedzeniu

Moduł nie importuje niczego z Databricks ani TensorFlow.
"""
import json
import math
import os
import glob
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Analysis:
	study_id: str
	analysis_id: str
	path: str

	@property
	def input_path(self):
		return os.path.join(self.path, "input.npy")

	@property
	def result_dir(self):
		return os.path.join(self.path, "result")

	@property
	def manifest_path(self):
		return os.path.join(self.result_dir, "manifest.json")

	def slice_path(self, index):
		return os.path.join(self.result_dir, "dicom", f"slice_{index:04d}.dcm")


def find_completed_analyses(data_root):
	"""Analizy z result/manifest.json i input.npy, posortowane (stabilna kolejność)."""
	pattern = os.path.join(data_root, "studies", "*", "analyses", "*", "result", "manifest.json")
	analyses = []
	for manifest in sorted(glob.glob(pattern)):
		analysis_dir = os.path.dirname(os.path.dirname(manifest))
		# Path zamiast split("/"): działa z separatorami Linuksa (Databricks) i Windowsa
		directory = Path(analysis_dir)
		analysis = Analysis(study_id=directory.parents[1].name, analysis_id=directory.name, path=analysis_dir)
		if os.path.exists(analysis.input_path):
			analyses.append(analysis)
	return analyses


@dataclass(frozen=True)
class Geometry:
	rows: int
	cols: int
	row_spacing_mm: float   # odległość między wierszami (oś y)
	col_spacing_mm: float   # odległość między kolumnami (oś x)
	slice_spacing_mm: float
	# Flagi jakości — nie wpływają na obliczenia, służą do ostrzeżeń i kontroli
	spacing_from_manifest: bool = False   # True gdy odstęp pochodzi z manifest.json backendu
	spacing_uniform: bool = True           # False gdy odstępy między przekrojami są nierówne
	spacing_max_deviation_mm: float = 0.0  # maks. odchylenie od mediany odstępu


def _spacing_from_positions(positions_mm):
	"""Odstęp (mediana odległości kolejnych przekrojów) i flaga równomierności.

	positions_mm: posortowana lista współrzędnych z wzdłuż osi skanowania (w mm).
	Zwraca (median_spacing, uniform, max_deviation).
	"""
	if len(positions_mm) < 2:
		return None, True, 0.0
	diffs = [abs(positions_mm[i + 1] - positions_mm[i]) for i in range(len(positions_mm) - 1)]
	# mediana jest odporna na pojedyncze skoki (np. uszkodzony nagłówek jednego pliku)
	sorted_diffs = sorted(diffs)
	n = len(sorted_diffs)
	median = sorted_diffs[n // 2] if n % 2 else (sorted_diffs[n // 2 - 1] + sorted_diffs[n // 2]) / 2
	if median == 0:
		return None, True, 0.0
	max_dev = max(abs(d - median) for d in diffs)
	# nierównomierne: odchylenie > 10% mediany lub > 0.5 mm
	uniform = max_dev <= max(0.5, 0.1 * median)
	return median, uniform, max_dev


def _z_positions(dicom_files):
	"""Pozycje wzdłuż osi z (mm) z atrybutu ImagePositionPatient, posortowane.

	Wykrywa oś skanowania z wektora ImageOrientationPatient.
	Gdy atrybut jest niedostępny, zwraca pustą listę.
	"""
	import pydicom
	entries = []
	for path in dicom_files:
		try:
			ds = pydicom.dcmread(path, stop_before_pixels=True)
			pos = [float(v) for v in ds.ImagePositionPatient]
			entries.append((pos, path))
		except Exception:
			continue
	if not entries:
		return []
	# Oś skanowania: wyznaczamy jako kierunek normalny do płaszczyzny obrazu.
	# Wystarczy znaleźć, która ze współrzędnych x/y/z zmienia się najbardziej.
	coords = [e[0] for e in entries]
	ranges = [max(c[i] for c in coords) - min(c[i] for c in coords) for i in range(3)]
	axis = ranges.index(max(ranges))
	return sorted(e[0][axis] for e in entries)


def read_geometry(analysis):
	"""Geometria z wyników analizy.

	Kolejność priorytetów dla slice_spacing_mm:
	  1. manifest.json["geometry"]["slice_spacing_mm"]  — zapisane przez backend
	  2. różnice ImagePositionPatient kolejnych kopii DICOM w result/dicom/
	  3. SpacingBetweenSlices lub SliceThickness z nagłówka pierwszego pliku DICOM
	"""
	import pydicom

	# --- pixel spacing z pierwszego pliku DICOM (niezależny od wyboru metody slice spacing) ---
	first = pydicom.dcmread(analysis.slice_path(0), stop_before_pixels=True)
	row_spacing, col_spacing = (float(v) for v in first.PixelSpacing)
	rows, cols = int(first.Rows), int(first.Columns)

	spacing_from_manifest = False
	spacing_uniform = True
	spacing_max_dev = 0.0

	# --- priorytet 1: manifest.json backendu ---
	slice_spacing = None
	try:
		manifest = json.loads(open(analysis.manifest_path).read())
		geom = manifest.get("geometry") or {}
		if geom.get("slice_spacing_mm"):
			slice_spacing = float(geom["slice_spacing_mm"])
			spacing_from_manifest = True
			spacing_uniform = bool(geom.get("spacing_uniform", True))
			spacing_max_dev = float(geom.get("spacing_max_deviation_mm", 0.0))
	except Exception:
		pass

	# --- priorytet 2: ImagePositionPatient z kopii DICOM ---
	if not slice_spacing:
		dicom_dir = os.path.join(analysis.result_dir, "dicom")
		dicom_files = sorted(glob.glob(os.path.join(dicom_dir, "*.dcm")))
		if len(dicom_files) >= 2:
			positions = _z_positions(dicom_files)
			if len(positions) >= 2:
				slice_spacing, spacing_uniform, spacing_max_dev = _spacing_from_positions(positions)

	# --- priorytet 3: nagłówek DICOM (może być błędny przy przerzedzeniu) ---
	if not slice_spacing:
		if getattr(first, "SpacingBetweenSlices", None):
			slice_spacing = abs(float(first.SpacingBetweenSlices))
		elif getattr(first, "SliceThickness", None):
			slice_spacing = abs(float(first.SliceThickness))

	if not slice_spacing:
		raise ValueError(
			f"cannot determine slice spacing for analysis {analysis.analysis_id}; "
			f"no manifest geometry, no ImagePositionPatient, no SpacingBetweenSlices")

	return Geometry(rows=rows, cols=cols, row_spacing_mm=row_spacing, col_spacing_mm=col_spacing,
		slice_spacing_mm=slice_spacing, spacing_from_manifest=spacing_from_manifest,
		spacing_uniform=spacing_uniform, spacing_max_deviation_mm=spacing_max_dev)
