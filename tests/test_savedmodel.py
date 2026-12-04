"""Ładowanie prawdziwego SavedModel (ścieżka Keras 3 / tf.saved_model.load). Pomijane bez TensorFlow."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from heart_metrics.ensemble import SavedModelPredictor, predict_analysis


def test_exported_savedmodel_outputs_in_label_order(tmp_path):
	import keras
	inp = keras.Input((4, 8, 8, 1))
	h = keras.layers.Conv3D(2, 1)(inp)
	out1 = keras.layers.Conv3D(1, 1, name="out_L1")(h)
	out2 = keras.layers.Lambda(lambda t: t * 0 + 5.0, name="out_L2")(out1)
	model = keras.Model(inp, [out1, out2])
	path = str(tmp_path / "m0")
	if hasattr(model, "export"):
		model.export(path)  # Keras 3: SavedModel
	else:
		model.save(path)  # Keras 2: SavedModel
	predictor = SavedModelPredictor(path, ["1", "2"])
	x = np.random.rand(1, 4, 8, 8, 1).astype(np.float32)
	heatmaps = predictor.predict(x)
	assert [h.shape for h in heatmaps] == [(4, 8, 8), (4, 8, 8)]
	assert np.allclose(heatmaps[1], 5.0)  # druga etykieta = drugie wyjście
	points, ensemble = predict_analysis([predictor], x, ["1", "2"])
	assert ensemble["2"]["constant"] is True and ensemble["1"]["shape"] == [4, 8, 8]
	assert points["m0"]["2"]["constant"] is True


def test_keras2_savedmodel_with_optimizer_via_tf_keras(tmp_path):
	"""Model jak z oryginalnego treningu: Keras 2, skompilowany i trenowany (stan optymalizatora w SavedModel)."""
	k2 = pytest.importorskip("tf_keras")
	inp = k2.Input((4, 8, 8, 1))
	h = k2.layers.Conv3D(2, 1)(inp)
	model = k2.Model(inp, [k2.layers.Conv3D(1, 1, name="out_L1")(h), k2.layers.Conv3D(1, 1, name="out_L2")(h)])
	model.compile(optimizer=k2.optimizers.Adam(1e-3), loss="mse")
	x = np.random.rand(2, 4, 8, 8, 1).astype(np.float32)
	model.fit(x, [x, x], epochs=1, verbose=0)
	path = str(tmp_path / "m1")
	model.save(path)
	predictor = SavedModelPredictor(path, ["1", "2"])
	assert predictor._keras is not None  # wczytany przez tf_keras, nie przez sygnaturę
	heatmaps = predictor.predict(x[:1])
	expected = model.predict(x[:1], verbose=0)
	assert np.allclose(heatmaps[0], expected[0][0, ..., 0]) and np.allclose(heatmaps[1], expected[1][0, ..., 0])
