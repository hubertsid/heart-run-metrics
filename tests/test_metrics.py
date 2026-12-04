import os
import json

import numpy as np
import pandas as pd
import pytest

from heart_metrics.metrics import MetricsConfig, run_metrics, model_agreement, cleanup_files, cache_dir_for
from heart_metrics.discovery import find_completed_analyses, read_geometry
from heart_metrics.uncertainty import mha_uncertainty, e_cpv
from heart_metrics.quantiles import quantile_edges, assign_bins, quantile_binning
from conftest import LABELS, FakePredictor, make_analysis

quiet = lambda *_: None


@pytest.fixture
def backend(tmp_path):
	root = tmp_path / "studies"
	make_analysis(root, "s1", "a1")
	make_analysis(root, "s2", "a2", with_sbs=False)
	make_analysis(root, "s3", "a3", completed=False)
	make_analysis(root, "s4", "a4", with_input=False)
	return str(root)


def config_for(backend, tmp_path, **kw):
	return MetricsConfig(data_root=backend, metrics_root=str(tmp_path / "metrics"), labels=LABELS, **kw)


# --- miary niepewności ---

def test_mha_uncertainty_matches_paper_formula():
	assert mha_uncertainty(0.5) == pytest.approx(1 / (0.5 + 1e-6))
	assert mha_uncertainty(2.0) < mha_uncertainty(0.5)  # wyższy szczyt = mniejsza niepewność
	assert np.isnan(mha_uncertainty(0.0 - 1.0))          # liniowe wyjście: szczyt <= 0 -> nieokreślona


def test_e_cpv_is_mean_distance_from_mean_point():
	mean, cpv = e_cpv([[0, 0, 0], [0, 0, 2], [0, 0, 4]])
	assert mean.tolist() == [0, 0, 2]
	assert cpv == pytest.approx((2 + 0 + 2) / 3)
	assert e_cpv([[1, 1, 1]] * 5)[1] == 0


# --- Quantile Binning ---

def test_quantile_bins_are_equal_sized_and_ordered():
	values = np.arange(100, dtype=float)
	edges = quantile_edges(values, 5)
	assert edges[0] == -np.inf and edges[-1] == np.inf and len(edges) == 6
	bins = assign_bins(values, edges)
	assert set(np.unique(bins)) == {1, 2, 3, 4, 5}
	assert all(np.sum(bins == b) == 20 for b in range(1, 6))
	assert bins[0] == 1 and bins[-1] == 5          # najmniejsza niepewność -> B1
	assert assign_bins([1e9, -1e9], edges).tolist() == [5, 1]  # skrajne granice +-inf
	assert np.isnan(assign_bins([np.nan], edges)[0])


def test_quantile_binning_per_landmark_and_min_samples():
	df = pd.DataFrame({"landmark": ["1"] * 40 + ["2"] * 10, "e_cpv_mm": np.r_[np.arange(40), np.arange(10)]})
	out, thresholds = quantile_binning(df, ["e_cpv_mm"], q=5, min_samples=30)
	assert out.loc[out.landmark == "1", "e_cpv_mm_bin"].notna().all()
	assert out.loc[out.landmark == "2", "e_cpv_mm_bin"].isna().all()   # za mało badań
	status = thresholds.groupby("landmark")["status"].first().to_dict()
	assert status == {"1": "ok", "2": "insufficient_data"}
	assert (thresholds["calibration_type"] == "unlabeled").all() and len(thresholds) == 10


# --- przebieg ---

def test_run_metrics_end_to_end(backend, tmp_path, centers):
	predictors = [FakePredictor(f"m{i}", centers) for i in range(4)]
	predictors.append(FakePredictor("m4", centers, offset=(0, 0, 20), constant_labels=["3"]))
	config = config_for(backend, tmp_path, min_models=4, qb_min_samples=2)
	result = run_metrics(config, predictors, "fp123456", [p.name for p in predictors], log=quiet)
	s, lm, mp = result["summary"], result["landmark_metrics"], result["model_predictions"]

	assert s["n_analyses"] == 2 and s["n_landmarks"] == 6 and len(mp) == 30 and not s["errors"]
	row1 = lm[(lm.analysis_id == "a1") & (lm.landmark == "1")].iloc[0]
	row3 = lm[(lm.analysis_id == "a1") & (lm.landmark == "3")].iloc[0]
	# S-MHA z modelu produkcyjnego m0
	assert row1["s_mha_model"] == "m0" and row1["s_mha"] == pytest.approx(1 / (row1["s_mha_peak"] + 1e-6))
	# E-MHA: 4 zgodne modele dominują średnią heatmapę -> punkt w miejscu konsensusu
	assert row1["e_mha_x_px"] == pytest.approx(30 * 96 / 64)
	assert row1["e_mha_peak"] < row1["s_mha_peak"]  # odstający m4 obniża szczyt średniej
	# E-CPV: m4 przesunięty o 20 px heatmapy w x (20 * 96/64 * 1.25 mm = 37.5 mm)
	expected = (4 * 37.5 / 5 + (37.5 - 37.5 / 5)) / 5
	assert row1["e_cpv_mm"] == pytest.approx(expected)
	# punkt 3: m4 ma stałą heatmapę (nie głosuje w konsensusie, ale liczy się do E-CPV jak w artykule)
	assert row3["n_models_valid"] == 4 and row3["accepted_default"]
	assert not row1["accepted_default"]
	# przedziały QB obecne dla wszystkich trzech miar
	for m in ("s_mha_bin", "e_mha_bin", "e_cpv_mm_bin"):
		assert lm[m].notna().all()
	assert set(result["qb_thresholds"]["measure"]) == {"s_mha", "e_mha", "e_cpv_mm"}
	assert model_agreement(mp).iloc[-1]["model"] == "m4"
	out = s["output_dir"]
	for name in ("landmark_metrics.csv", "model_predictions.csv", "qb_thresholds.csv", "manifest.json"):
		assert os.path.exists(os.path.join(out, name))


def test_cache_incremental_and_old_format_recomputed(backend, tmp_path, centers):
	predictors = [FakePredictor(f"m{i}", centers) for i in range(3)]
	config = config_for(backend, tmp_path)
	run_metrics(config, predictors, "fp1", ["m0", "m1", "m2"], log=quiet)
	run_metrics(config, predictors, "fp1", ["m0", "m1", "m2"], log=quiet)
	assert all(p.calls == 2 for p in predictors)   # drugi przebieg z cache
	# plik cache w starym formacie (bez E-MHA) liczony ponownie
	path = os.path.join(cache_dir_for(config, "fp1"), "a1.json")
	data = json.load(open(path)); data.pop("ensemble"); json.dump(data, open(path, "w"))
	r = run_metrics(config, predictors, "fp1", ["m0", "m1", "m2"], log=quiet)
	assert r["summary"]["n_new_analyses"] == 1


def test_cleanup_removes_previous_runs_and_stale_caches(backend, tmp_path, centers):
	predictors = [FakePredictor(f"m{i}", centers) for i in range(3)]
	config = config_for(backend, tmp_path)
	run_metrics(config, predictors, "old_fp", ["m0", "m1", "m2"], log=quiet)
	run_metrics(config, predictors, "new_fp", ["m0", "m1", "m2"], log=quiet)
	legacy = tmp_path / "datasets"
	for d in ("cache/x", "snapshots/ds_1", "keep_me"):
		os.makedirs(legacy / d)
	removed = cleanup_files(config, "new_fp", legacy_roots=[str(legacy)], log=quiet)
	root = tmp_path / "metrics"
	assert not (root / "latest").exists()
	assert not os.path.exists(cache_dir_for(config, "old_fp"))
	assert os.path.exists(cache_dir_for(config, "new_fp"))          # bieżący cache zostaje
	assert not (legacy / "cache").exists() and not (legacy / "snapshots").exists()
	assert (legacy / "keep_me").exists()                            # tylko katalogi create-dataset
	cleanup_files(config, "new_fp", clear_cache=True, log=quiet)
	assert not os.path.exists(cache_dir_for(config, "new_fp"))
	assert len(removed) == 4


def test_failing_analysis_does_not_stop_run(backend, tmp_path, centers):
	class Broken(FakePredictor):
		def predict(self, x):
			raise RuntimeError("boom")
	result = run_metrics(config_for(backend, tmp_path), [Broken("m0", centers)], "fpx", ["m0"], log=quiet)
	assert len(result["summary"]["errors"]) == 2 and result["landmark_metrics"].empty
	assert os.path.exists(os.path.join(result["summary"]["output_dir"], "manifest.json"))


def test_anatomical_reference_rejects_outlier_landmark(backend, tmp_path, centers):
	bad = dict(centers); bad["3"] = (33, 63, 63)
	predictors = [FakePredictor(f"m{i}", bad) for i in range(3)]
	ranges = {("1", "2"): (0.0, 100.0), ("1", "3"): (0.0, 100.0), ("2", "3"): (0.0, 100.0)}
	result = run_metrics(config_for(backend, tmp_path), predictors, "fpa", ["m0", "m1", "m2"], ranges, log=quiet)
	lm = result["landmark_metrics"]
	row3 = lm[(lm.analysis_id == "a1") & (lm.landmark == "3")].iloc[0]
	assert not row3["anatomical_ok"] and not row3["accepted_default"]


def test_geometry_uses_image_position_patient_not_sbs(tmp_path, centers):
    """read_geometry zawsze liczy odstęp z ImagePositionPatient, nie ze SpacingBetweenSlices."""
    from heart_metrics.discovery import read_geometry
    root = tmp_path / "studies"
    # Seria przerzedzona: 2 przekroje w odległości 4 mm (każdy z SBS=2 mm w nagłówku)
    from conftest import write_dicom
    for z in range(2):
        write_dicom(str(root / "s1" / "analyses" / "a1" / "result" / "dicom" / f"slice_{z:04d}.dcm"),
                    spacing=(1.5, 1.25), slice_spacing=2.0, z=z * 2, with_sbs=True)  # z*2 = faktyczny odstęp 4 mm
    import json, os
    os.makedirs(str(root / "s1" / "analyses" / "a1" / "result"), exist_ok=True)
    open(str(root / "s1" / "analyses" / "a1" / "result" / "manifest.json"), "w").write("{}")
    open(str(root / "s1" / "analyses" / "a1" / "input.npy"), "w").write("")  # placeholder
    from heart_metrics.discovery import Analysis
    a = Analysis(study_id="s1", analysis_id="a1", path=str(root / "s1" / "analyses" / "a1"))
    g = read_geometry(a)
    # Faktyczny odstęp z pozycji: 4 mm, nie SpacingBetweenSlices=2 mm
    assert g.slice_spacing_mm == pytest.approx(4.0)
    assert g.spacing_from_manifest is False
    assert g.spacing_uniform is True


def test_geometry_reads_from_manifest_when_present(tmp_path):
    """Gdy manifest.json ma pole geometry, odstęp pochodzi stamtąd."""
    import json, os, numpy as np
    from conftest import write_dicom
    from heart_metrics.discovery import Analysis, read_geometry
    root = tmp_path / "studies"
    for z in range(2):
        write_dicom(str(root / "s1" / "analyses" / "a1" / "result" / "dicom" / f"slice_{z:04d}.dcm"),
                    spacing=(1.5, 1.25), slice_spacing=2.0, z=z)
    result_dir = root / "s1" / "analyses" / "a1" / "result"
    # manifest z geometrią od backendu (np. po przerzedzeniu: 6 mm)
    json.dump({"geometry": {"slice_spacing_mm": 6.0, "spacing_uniform": True,
                            "spacing_max_deviation_mm": 0.0}},
              open(str(result_dir / "manifest.json"), "w"))
    open(str(root / "s1" / "analyses" / "a1" / "input.npy"), "w").write("")
    a = Analysis(study_id="s1", analysis_id="a1", path=str(root / "s1" / "analyses" / "a1"))
    g = read_geometry(a)
    assert g.slice_spacing_mm == pytest.approx(6.0)
    assert g.spacing_from_manifest is True


def test_geometry_non_uniform_spacing_flagged(tmp_path):
    """Nierówne odstępy między przekrojami powodują spacing_uniform=False."""
    import json, os
    from conftest import write_dicom
    from heart_metrics.discovery import Analysis, read_geometry
    root = tmp_path / "studies"
    spacings = [2.0, 2.0, 5.0, 2.0]  # jeden skok = nierównomierne
    cum = 0.0
    for i, sp in enumerate(spacings):
        write_dicom(str(root / "s1" / "analyses" / "a1" / "result" / "dicom" / f"slice_{i:04d}.dcm"),
                    spacing=(1.5, 1.25), slice_spacing=2.0, z=0)
        # nadpisz ImagePositionPatient ręcznie
        import pydicom
        p = str(root / "s1" / "analyses" / "a1" / "result" / "dicom" / f"slice_{i:04d}.dcm")
        ds = pydicom.dcmread(p)
        ds.ImagePositionPatient = [0.0, 0.0, cum]
        ds.save_as(p)
        cum += sp
    result_dir = root / "s1" / "analyses" / "a1" / "result"
    os.makedirs(str(result_dir), exist_ok=True)
    json.dump({}, open(str(result_dir / "manifest.json"), "w"))
    open(str(root / "s1" / "analyses" / "a1" / "input.npy"), "w").write("")
    a = Analysis(study_id="s1", analysis_id="a1", path=str(root / "s1" / "analyses" / "a1"))
    g = read_geometry(a)
    assert g.spacing_uniform is False
    assert g.spacing_max_deviation_mm > 1.0
