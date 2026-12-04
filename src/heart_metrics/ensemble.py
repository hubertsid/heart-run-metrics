"""Predykcja zespołem modeli foldów i wyciąganie położeń szczytów heatmap.

Modele to katalogi SavedModel (m0, m1, ...) z treningu keypoint_detection_heart.
Kolejność prób wczytania (modele zapisane w Keras 2, razem z optymalizatorem):
  1. tf_keras.models.load_model(compile=False) - Keras 2 dla TF >= 2.16 (paczka tf_keras);
     nie odtwarza optymalizatora, więc omija błąd "'_UserObject' object has no attribute 'add_slot'",
  2. tf.keras.models.load_model - TF <= 2.15 (Keras 2 wbudowany, jak w backendzie),
  3. tf.saved_model.load + sygnatura serving_default - ostatnia deska ratunku.
"""
import os
import re
import hashlib

import numpy as np


def model_fingerprint(model_dirs):
	"""Szybki odcisk zestawu modeli: SHA-256 plików saved_model.pb + nazwy i rozmiary pozostałych plików.
	Zmiana któregokolwiek modelu unieważnia cache predykcji."""
	digest = hashlib.sha256()
	for model_dir in model_dirs:
		digest.update(os.path.basename(os.path.normpath(model_dir)).encode())
		for root, _, files in sorted(os.walk(model_dir)):
			for name in sorted(files):
				path = os.path.join(root, name)
				rel = os.path.relpath(path, model_dir)
				digest.update(f"{rel}:{os.path.getsize(path)}".encode())
				if name == "saved_model.pb":
					with open(path, "rb") as f:
						digest.update(f.read())
	return digest.hexdigest()[:16]


def _load_keras2(model_dir):
	"""Model Keras 2 albo None, jeśli żaden loader Keras 2 nie jest dostępny / nie zadziałał."""
	errors = []
	loaders = []
	try:
		import tf_keras
		loaders.append(("tf_keras", tf_keras.models.load_model))
	except ImportError:
		errors.append("tf_keras not installed")
	import tensorflow as tf
	loaders.append(("tf.keras", tf.keras.models.load_model))
	for name, load in loaders:
		try:
			model = load(model_dir, compile=False)
		except Exception as e:
			errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
			continue
		# SavedModel bez metadanych Keras 2 bywa "wczytany" jako obiekt bez predict - wtedy dalej
		if hasattr(model, "predict"):
			return model, errors
		errors.append(f"{name}: loaded object is not a Keras model")
	return None, errors


class SavedModelPredictor:
	"""Jeden model foldu. predict(x) -> lista heatmap 3D (z, y, x) w kolejności etykiet."""

	def __init__(self, model_dir, labels):
		import tensorflow as tf

		self.name = os.path.basename(os.path.normpath(model_dir))
		self.labels = list(labels)
		self._signature = None
		self._keras, errors = _load_keras2(model_dir)
		if self._keras is None:
			try:
				loaded = tf.saved_model.load(model_dir)
			except Exception as e:
				raise RuntimeError(
					f"cannot load model {model_dir}. Add the 'tf_keras' package to the environment "
					f"(Keras 2 loader for TensorFlow >= 2.16). Attempts: {errors + [f'tf.saved_model.load: {type(e).__name__}: {e}']}") from e
			signatures = getattr(loaded, "signatures", {})
			key = "serving_default" if "serving_default" in signatures else next(iter(signatures), None)
			if key is None:
				raise ValueError(f"{model_dir}: no Keras model and no serving signature")
			self._loaded = loaded  # trzymamy referencję, żeby sygnatura nie została zwolniona
			self._signature = signatures[key]

	def predict(self, x):
		import tensorflow as tf

		if self._keras is not None:
			outputs = self._keras.predict(x, verbose=0)
			if not isinstance(outputs, (list, tuple)):
				outputs = [outputs]
			return [squeeze_heatmap(o) for o in outputs]
		input_name = next(iter(self._signature.structured_input_signature[1]))
		result = self._signature(**{input_name: tf.constant(x, dtype=tf.float32)})
		return [squeeze_heatmap(result[k].numpy()) for k in order_output_keys(result.keys(), self.labels)]


def order_output_keys(keys, labels):
	"""Kolejność wyjść sygnatury zgodna z etykietami.
	Keras 2 nazywa wyjścia jak warstwy (out_L1, ...), Keras 3 eksport: output_0, output_1, ..."""
	keys = list(keys)
	by_label = {}
	for key in keys:
		match = re.search(r"L(\d+)", key)
		if match:
			by_label[match.group(1)] = key
	if all(str(label) in by_label for label in labels):
		return [by_label[str(label)] for label in labels]

	def natural(key):
		numbers = re.findall(r"\d+", key)
		return (int(numbers[-1]) if numbers else -1, key)

	ordered = sorted(keys, key=natural)
	if len(ordered) != len(labels):
		raise ValueError(f"model has {len(ordered)} outputs, expected {len(labels)} labels")
	return ordered


def squeeze_heatmap(array):
	"""(1, z, y, x, 1) / (z, y, x, 1) / (z, y, x) -> (z, y, x)."""
	heatmap = np.asarray(array, dtype=np.float32)
	while heatmap.ndim > 3 and heatmap.shape[0] == 1:
		heatmap = heatmap[0]
	while heatmap.ndim > 3 and heatmap.shape[-1] == 1:
		heatmap = heatmap[..., 0]
	if heatmap.ndim != 3:
		raise ValueError(f"unexpected heatmap shape {np.shape(array)}")
	return heatmap


def heatmap_peak(heatmap):
	"""Położenie szczytu (z, y, x) w jednostkach heatmapy, wartość szczytu i flaga stałej heatmapy."""
	peak_value = float(np.max(heatmap))
	constant = bool(peak_value == float(np.min(heatmap)))
	z, y, x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
	return {"z": int(z), "y": int(y), "x": int(x), "peak": peak_value, "constant": constant,
		"shape": [int(s) for s in heatmap.shape]}


def predict_analysis(predictors, input_array, labels):
	"""Szczyty heatmap jednej analizy.

	Zwraca (per_model, ensemble):
	  per_model = {model: {etykieta: szczyt}} - podstawa S-MHA i E-CPV,
	  ensemble  = {etykieta: szczyt uśrednionej heatmapy wszystkich modeli} - E-MHA
	              (Schöbs i in. 2023, wzór 4: punkt i aktywacja z maksimum średniej heatmapy).
	"""
	per_model = {}
	sums = None
	for predictor in predictors:
		heatmaps = predictor.predict(input_array)
		if len(heatmaps) != len(labels):
			raise ValueError(f"{predictor.name}: {len(heatmaps)} outputs, expected {len(labels)}")
		per_model[predictor.name] = {str(label): heatmap_peak(h) for label, h in zip(labels, heatmaps)}
		heatmaps = [np.asarray(h, dtype=np.float64) for h in heatmaps]
		sums = heatmaps if sums is None else [a + b for a, b in zip(sums, heatmaps)]
	ensemble = {str(label): heatmap_peak(total / len(predictors)) for label, total in zip(labels, sums)}
	return per_model, ensemble
