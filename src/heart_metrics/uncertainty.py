"""Miary niepewności punktów według Schöbs i in. (2023), "Uncertainty Estimation for
Heatmap-based Landmark Localization", IEEE TMI 42(4):
  - S-MHA (wzór 3): 1 / (maksimum heatmapy jednego modelu + eps),
  - E-MHA (wzór 5): 1 / (maksimum uśrednionej heatmapy zespołu + eps),
  - E-CPV (wzory 6-7): średnia odległość punktów modeli od ich średniego punktu.
Wyższa wartość = większa niepewność. E-CPV liczona w mm (w artykule w pikselach),
żeby była porównywalna między badaniami o różnej rozdzielczości.

Model ma liniowe wyjście, więc szczyt może być <= 0; wtedy S-MHA/E-MHA są nieokreślone (NaN).
"""
import numpy as np

EPS = 1e-6


def mha_uncertainty(peak, eps=EPS):
	peak = float(peak)
	return float(1.0 / (peak + eps)) if peak + eps > 0 else float("nan")


def e_cpv(points_mm):
	"""points_mm: tablica (T, 3) punktów modeli w mm -> (średni punkt, E-CPV w mm)."""
	points_mm = np.asarray(points_mm, dtype=float)
	mean = points_mm.mean(axis=0)
	return mean, float(np.mean(np.linalg.norm(points_mm - mean, axis=1)))
