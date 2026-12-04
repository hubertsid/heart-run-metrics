# heart-run-metrics

Pipeline, który dla badań przetworzonych przez backend (`heart-backend`) liczy metryki zespołu 5 modeli foldów: niepewność punktów (S-MHA, E-MHA, E-CPV), przedziały Quantile Binning, kandydatów na pseudo-etykiety oraz klasyfikację HLHS / kontrola. Działa cyklicznie (domyślnie codziennie o 2:00).

**Każdy przebieg zastępuje poprzedni**: tabele Delta są nadpisywane, wyniki poprzedniego przebiegu i nieaktualne cache są usuwane, a pozostałości po dawnym `create-dataset` (tabele `pseudo_labels`, `ensemble_predictions`, `dataset_snapshots` oraz katalogi `cache/` i `snapshots/`) są kasowane. Historia przebiegów zostaje tylko w MLflow (jeśli podano `--mlflow-experiment`).

Pipeline wyłącznie czyta dane backendu i nie odczytuje danych osobowych (identyfikacja tylko przez `study_id` / `analysis_id`).

## Jak działa

1. **Wyszukiwanie** ukończonych analiz: `<data_root>/studies/<study_id>/analyses/<analysis_id>/` z `result/manifest.json` i `input.npy`.
2. **Predykcja**: każdy model dostaje zapisany przez backend `input.npy` (to samo wejście co model produkcyjny). Zapisywany jest szczyt heatmapy każdego modelu oraz szczyt uśrednionej heatmapy zespołu. Cache per analiza: `<metrics_root>/cache/<odcisk_modeli>-v2/`; liczone są tylko nowe badania.
3. **Metryki** dla każdego punktu (wg Schöbs i in., *Uncertainty Estimation for Heatmap-based Landmark Localization*, IEEE TMI 2023):

   | Metryka | Definicja | Uwagi |
   |---|---|---|
   | **S-MHA** | `1 / (szczyt heatmapy + ε)` jednego modelu | w `landmark_metrics` dla modelu produkcyjnego (`m0`), w `model_predictions` dla każdego modelu |
   | **E-MHA** | `1 / (maksimum uśrednionej heatmapy 5 modeli + ε)`; punkt z tego maksimum | miara całego zespołu |
   | **E-CPV** | średnia odległość punktów 5 modeli od ich średniego punktu, w mm | miara całego zespołu; w artykule w pikselach |

   Wyższa wartość = większa niepewność. Model ma liniowe wyjście, więc dla szczytu ≤ 0 S-MHA/E-MHA są nieokreślone (puste).

   Dodatkowo, jak wcześniej: konsensus (mediana punktów modeli) i rozrzut wokół niego, wiarygodność anatomiczna, `accepted_default` (kandydat na pseudo-etykietę) oraz odległość każdego modelu od konsensusu pozostałych.
4. **Quantile Binning bez kalibracji** (krok progów z sekcji IV-C1 artykułu): dla każdej miary i każdego punktu anatomicznego predykcje dzielone są na Q = 5 równolicznych przedziałów według niepewności (B1 = najpewniejsze, B5 = najmniej pewne). Progi wyznaczane są na bieżących badaniach, gdy jest ich co najmniej 30 na punkt; wcześniej przedziały są puste (`status = insufficient_data`).

   **Bez danych opisanych nie są wyznaczane granice błędu** (regresja izotoniczna, IV-C2) ani nie jest oceniana trafność przedziałów (Jaccard). To ranking niepewności, a nie przewidywany błąd (`calibration_type = unlabeled`).
5. **Klasyfikacja HLHS / kontrola** (gdy są klasyfikatory): cechy z konsensusu 7 punktów jak w treningu, głosowanie 5 liniowych SVM foldów, flaga `reliable`.

## Tabele (nadpisywane przy każdym przebiegu)

| Tabela | Wiersz | Najważniejsze kolumny |
|---|---|---|
| `landmark_metrics` | analiza × punkt | `consensus_*`, `spread_*`, `s_mha`, `s_mha_peak`, `e_mha`, `e_mha_peak`, `e_mha_*_px/mm`, `e_cpv_mm`, `s_mha_bin`, `e_mha_bin`, `e_cpv_mm_bin`, `anatomical_ok`, `accepted_default` |
| `model_predictions` | analiza × punkt × model | `heatmap_z/y/x`, `peak`, `s_mha`, `constant_heatmap`, `voted`, `dist_to_consensus_mm`, `dist_to_loo_consensus_mm` |
| `qb_thresholds` | miara × punkt × przedział | `alpha_low`, `alpha_high`, `n_samples`, `status`, `calibration_type` |
| `classifications` | analiza | `predicted_label`, `hlhs_votes`, `decision_mean`, `reliable`, `unreliable_reasons` |
| `metrics_run` | jeden wiersz | `run_id`, `created_at`, modele, odcisk, liczby, `qb_status`, parametry, błędy |

Te same dane są w plikach `<metrics_root>/latest/` (CSV + `manifest.json`).

**Porównywanie miar na dashboardzie:**
- E-MHA i E-CPV to miary zespołu (jedna wartość na badanie i punkt); porównuje się je między punktami, w czasie albo między zestawami modeli (`models_fingerprint`).
- Między modelami porównuje się S-MHA i `dist_to_loo_consensus_mm` z `model_predictions`. **Surowych wartości szczytów nie porównuj między modelami**: skala zależy od treningu (na prawdziwych modelach mediany szczytów różnią się kilkukrotnie). Porównuj pozycje w rankingu (`percent_rank`).

```sql
SELECT landmark,
       percentile(e_cpv_mm, 0.5) AS e_cpv_median_mm,
       percentile(e_mha, 0.5)    AS e_mha_median,
       count(*)                  AS n
FROM workspace.heart.landmark_metrics
GROUP BY landmark ORDER BY e_cpv_median_mm DESC
```

## Wymagania

1. **Modele foldów** `m0`…`m4` (katalogi SavedModel z treningu) w `/Volumes/workspace/heart/models/`.
2. **Środowisko** (definiowane w jobie): serverless, Python 3.12, `tensorflow`, `tf_keras`, `pydicom`, `scikit-learn`. Kod niczego nie instaluje. `tf_keras` jest potrzebny, bo modele to SavedModel Keras 2 zapisane razem z optymalizatorem.
3. **Klasyfikatory** (opcjonalnie): `classifier_hlhs_detection_0.pkl` … `_4.pkl` w `/Volumes/workspace/heart/models/classifier/`.
4. **Dane referencyjne**: `reference/training_predicted_landmarks.csv` (w repo; predykcje sieci na foldach testowych treningu, bez identyfikatorów badań) do testu anatomicznego, kontroli orientacji osi z i oceny odstawania cech.

## Uruchomienie

**Bundle:** `databricks bundle deploy`, potem `databricks bundle run run_metrics`.

**Ręcznie w UI (Jobs & Pipelines → Create job):** task type **Python script**, ścieżka `scripts/run_metrics_job.py`, compute **Serverless**, w **Environment and Libraries** zależności `tensorflow`, `tf_keras`, `pydicom`, `scikit-learn`. Parametry opcjonalne (domyślne pasują do backendu).

**Notebook** `notebooks/run_metrics.py`: ręczne uruchomienie z podglądem tabel (zależności dodaj raz w panelu *Environment*).

Argumenty: `--catalog`, `--schema`, `--data-root`, `--models-dir`, `--models`, `--primary-model` (m0), `--labels`, `--metrics-root`, `--max-spread-mm` (5.0), `--min-models` (3), `--min-peak` (0.0), `--reference-csv` (`auto`), `--classifiers-dir`, `--max-feature-distance` (1.5), `--qb-bins` (5), `--qb-min-samples` (30), `--limit` (0), `--cleanup` (true), `--clear-cache` (false: true = wszystkie badania liczone od nowa), `--legacy-dataset-root` (katalog po create-dataset; '' = nie usuwaj), `--mlflow-experiment`.

## Testy

```bash
pip install -e ".[test]"
pytest
KPD_TRAINING_RESULTS=<katalog wyników treningu> pytest   # + odtworzenie wyników klasyfikatorów (78/79)
```

## Ograniczenia

- Pseudo-etykiety i miary niepewności nie są miarami poprawności. Dokładność można mierzyć tylko na badaniach opisanych.
- Zespół to 5 modeli foldów (różne podzbiory danych treningowych), a nie 5 identycznych sieci z różną inicjalizacją jak w artykule Schöbsa i in.; rozrzut mierzy więc częściowo co innego.
- Progi Quantile Binning wyznaczane są na bieżących danych i zmieniają się wraz z nowymi badaniami; ranking jest względny (B1 to 20% najpewniejszych, niekoniecznie dobrych predykcji). Bezwzględne kontrole to zakresy anatomiczne, odległość cech od danych treningowych i `z_orientation_suspect`.
- Przy 5 modelach i CPU jedno badanie to ok. 30 s.

## Klasyfikacja HLHS/kontrola

Klasyfikację wykonuje **heart-backend** w etapie publish (5 liniowych SVM, wagi w pakiecie backendu
`hlhs_svm_v1.json`) i zapisuje ją w `result/classification.json`. run-metrics nie potrzebuje własnych
plików klasyfikatorów: odczytuje wynik backendu do tabeli `classifications` (kolumna `source = backend`)
i dodaje `plausibility_state` (kontrola wiarygodności punktów modelu produkcyjnego, ta sama co w aplikacji)
oraz `reliable` / `unreliable_reasons`. Starsze wyniki bez klasyfikacji mają `status = missing` — dolicza
je notebook `06_backfill_classification.py` w heart-backend.

Opcjonalnie, jeśli w `--classifiers-dir` są pliki `classifier_hlhs_detection_<i>.pkl`, run-metrics
klasyfikuje także konsensus pięciu modeli do osobnej tabeli `classifications_consensus`.
