"""Quantile Binning bez kalibracji (krok progów z Schöbs i in. 2023, sekcja IV-C1).

Predykcje sortowane według niepewności dzielone są na Q równolicznych przedziałów;
granice przedziałów to kwantyle niepewności, skrajne ustawione na -inf / +inf, żeby każda
nowa predykcja wpadła do któregoś przedziału. B1 = najmniejsza niepewność, BQ = największa.

Bez danych opisanych NIE wyznaczamy granic błędu (regresja izotoniczna, sekcja IV-C2)
ani nie oceniamy przedziałów (Jaccard, trafność granic) - to ranking niepewności,
a progi wyznaczane są na bieżących danych (calibration_type = "unlabeled").
"""
import numpy as np
import pandas as pd


def quantile_edges(values, q):
	"""Granice Q przedziałów (q + 1 liczb) z kwantyli; skrajne = -inf / +inf."""
	values = np.asarray(values, dtype=float)
	values = values[np.isfinite(values)]
	inner = np.quantile(values, np.linspace(0, 1, q + 1)[1:-1]) if len(values) else np.array([])
	return np.concatenate(([-np.inf], inner, [np.inf]))


def assign_bins(values, edges):
	"""Numer przedziału 1..Q (NaN dla wartości nieokreślonych)."""
	values = np.asarray(values, dtype=float)
	bins = np.searchsorted(edges[1:-1], values, side="right") + 1
	return np.where(np.isfinite(values), bins, np.nan)


def quantile_binning(df, measures, group_column="landmark", q=5, min_samples=30):
	"""Dodaje do df kolumny <miara>_bin i zwraca (df, tabela progów).

	Progi wyznaczane osobno dla każdej miary i każdej grupy (punktu anatomicznego).
	Grupa z mniej niż min_samples wartościami nie dostaje przedziałów (status insufficient_data),
	bo progi z kilku badań byłyby przypadkowe.
	"""
	df = df.copy()
	rows = []
	for measure in measures:
		bin_column = f"{measure}_bin"
		df[bin_column] = np.nan
		if measure not in df.columns:
			continue
		for group, part in df.groupby(group_column):
			values = part[measure].to_numpy(dtype=float)
			n = int(np.isfinite(values).sum())
			status = "ok" if n >= min_samples else "insufficient_data"
			edges = quantile_edges(values, q) if n else np.full(q + 1, np.nan)
			if status == "ok":
				df.loc[part.index, bin_column] = assign_bins(values, edges)
			for b in range(q):
				rows.append({"calibration_type": "unlabeled", "measure": measure, group_column: group,
					"q": q, "bin": b + 1, "alpha_low": float(edges[b]), "alpha_high": float(edges[b + 1]),
					"n_samples": n, "min_samples": min_samples, "status": status})
	return df, pd.DataFrame(rows)
