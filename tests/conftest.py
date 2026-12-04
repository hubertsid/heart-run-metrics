import os
import json

import numpy as np
import pytest

from heart_metrics.ensemble import heatmap_peak

LABELS = ["1", "2", "3"]
SHAPE = (34, 64, 64)  # heatmapa (z, y, x)


def write_dicom(path, rows=128, cols=96, spacing=(1.5, 1.25), slice_spacing=2.0, z=0, with_sbs=True):
	import pydicom
	from pydicom.dataset import Dataset, FileMetaDataset
	from pydicom.uid import ExplicitVRLittleEndian, generate_uid

	meta = FileMetaDataset()
	meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
	meta.MediaStorageSOPInstanceUID = generate_uid()
	meta.TransferSyntaxUID = ExplicitVRLittleEndian
	ds = Dataset()
	ds.file_meta = meta
	ds.SOPClassUID = meta.MediaStorageSOPClassUID
	ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
	ds.Rows, ds.Columns = rows, cols
	ds.PixelSpacing = list(spacing)
	if with_sbs:
		ds.SpacingBetweenSlices = slice_spacing
	ds.ImagePositionPatient = [0.0, 0.0, float(z * slice_spacing)]
	os.makedirs(os.path.dirname(path), exist_ok=True)
	try:
		ds.save_as(path, enforce_file_format=True)
	except TypeError:
		ds.is_little_endian, ds.is_implicit_VR = True, False
		ds.save_as(path, write_like_original=False)


def make_analysis(root, study_id, analysis_id, completed=True, with_input=True, with_sbs=True):
	path = os.path.join(root, "studies", study_id, "analyses", analysis_id)
	for z in (0, 1):
		write_dicom(os.path.join(path, "result", "dicom", f"slice_{z:04d}.dcm"), z=z, with_sbs=with_sbs)
	if with_input:
		np.save(os.path.join(path, "input.npy"), np.zeros((1, 34, 8, 8, 1), dtype=np.float32))
	if completed:
		with open(os.path.join(path, "result", "manifest.json"), "w") as f:
			json.dump({"ok": True}, f)
	return path


def gaussian(center, shape=SHAPE, sigma=1.5):
	z, y, x = np.indices(shape)
	cz, cy, cx = center
	return np.exp(-((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2)).astype(np.float32)


class FakePredictor:
	"""Model zwracający heatmapy ze szczytami w zadanych miejscach (przesuniętych o offset)."""

	def __init__(self, name, centers, offset=(0, 0, 0), constant_labels=()):
		self.name = name
		self.centers = centers
		self.offset = offset
		self.constant_labels = set(constant_labels)
		self.calls = 0

	def predict(self, x):
		self.calls += 1
		out = []
		for label in LABELS:
			if label in self.constant_labels:
				out.append(np.zeros(SHAPE, dtype=np.float32))
			else:
				c = [a + b for a, b in zip(self.centers[label], self.offset)]
				out.append(gaussian(c))
		return out


@pytest.fixture
def centers():
	return {"1": (10, 20, 30), "2": (15, 40, 12), "3": (25, 8, 50)}


@pytest.fixture
def point():
	def _point(z, y, x, peak=1.0, constant=False):
		return {"z": z, "y": y, "x": x, "peak": peak, "constant": constant, "shape": list(SHAPE)}
	return _point
