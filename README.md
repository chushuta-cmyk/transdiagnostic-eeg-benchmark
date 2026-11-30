# An Open Multi-Cohort EEG Benchmark for Spectral Parameterization, Sensor Graphs, and Reproducibility Audits

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0 (Derived Artifacts)](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](release_artifacts/DATA_LICENSES.md)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-orange.svg)](https://pytorch.org/)
[![specparam v2.0.0rc7](https://img.shields.io/badge/specparam-v2.0.0rc7-blue.svg)](https://specparam-tools.github.io/)

An open-source computational neuroinformatics pipeline for **19-channel spatial harmonization**, **passband-interior `[2.0, 30.0] Hz` spectral parameterization (`specparam v2.0.0rc7` & `fooof v1.1.1`)**, **Orthogonal Minimum Spanning Tree (OMST) sensor-graph construction**, **participant-grouped classification and clinical regression benchmarking**, **Riemannian spatial covariance baselines**, and **BIDS/EDF reproducibility auditing** across seven public resting-state EEG cohorts (`N = 564` unique primary participants across `675` primary sessions; `+5` unique individuals appearing only in the secondary Study 2b eyes-open cohort [`58` unique EO participants, of whom `53` overlap with the `56` primary EC participants, yielding `61` unique Study 2 individuals]; `N = 569` total unique individuals across `733` deduplicated recordings and `13,927` unique channel spectra).

> **Layered Licensing:** Original Python source code (`src/`, `scripts/`) is released under the **MIT License** ([LICENSE](LICENSE)). Derived benchmark CSVs and release manifests (`release_artifacts/`) are released under **CC BY 4.0** ([release_artifacts/DATA_LICENSES.md](release_artifacts/DATA_LICENSES.md)), preserving upstream OpenNeuro **CC0** (`ds004902`, `ds003478`, `ds002778`, `ds004504`, `ds003490`, `ds004584`) and Figshare **CC BY 4.0** (`4244171`) terms. Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). Raw EDF/SET binaries remain with their respective upstream archives and are excluded from this repository.

---

## Multi-Cohort Dataset Manifest

| Cohort | Study & Accession | Upstream License | Analyzed N (Pts / Sess) | Design & Protocol | Native Array & Harmonized Rate |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Study 1** | Sleep Deprivation ([OpenNeuro `ds004902`](https://openneuro.org/datasets/ds004902)) | CC0 | 71 / 142 | Within-subject crossover (36 h sleep deprivation vs. normal sleep, EO) | 64-ch BrainVision actiCHamp (500 → 250 Hz) |
| **Study 2** | Outpatient MDD ([Figshare `4244171`](https://doi.org/10.6084/m9.figshare.4244171)) | CC BY 4.0 | Primary EC: 56 / 56; Secondary EO: 58 / 58 (53 EC-overlap + 5 EO-only = 61 unique Study 2; 181 EDFs audited) | DSM-IV MDD vs. controls; SHA-256 duplicate hashing, ID-prefixed EO checks, & acquisition batch auditing | 19-ch clinical linked-ear (`-LE`) system (256 → 250 Hz) |
| **Study 3** | University Depression ([OpenNeuro `ds003478`](https://openneuro.org/datasets/ds003478)) | CC0 | 119 / 119 | Student BDI-II ≥ 14 vs. ≤ 7 screening (EO) | 64-ch BioSemi ActiveTwo (500 → 250 Hz) |
| **Study 4** | UCSD Parkinson's Disease ([OpenNeuro `ds002778`](https://openneuro.org/datasets/ds002778)) | CC0 | 31 / 46 | 15 PD paired ON/OFF medication vs. 16 HC (EO fixation) | 32-ch BioSemi ActiveTwo (512 → 250 Hz) |
| **Study 5** | Clinical Dementia ([OpenNeuro `ds004504`](https://openneuro.org/datasets/ds004504)) | CC0 | 88 / 88 | 36 AD, 23 FTD, 29 HC with MMSE (EC) | 19-ch Nihon Kohden (500 → 250 Hz) |
| **Study 6** | UNM Parkinson's Disease ([OpenNeuro `ds003490`](https://openneuro.org/datasets/ds003490)) | CC0 | 50 / 75 | 25 PD paired ON/OFF vs. 25 HC isolated from 60 s pure EO rest (+74 pure EC sensitivity) | 64-ch BrainVision (500 → 250 Hz) |
| **Study 7** | Iowa Parkinson's Disease ([OpenNeuro `ds004584`](https://openneuro.org/datasets/ds004584)) | CC0 | 149 / 149 | 100 PD ON-medication vs. 49 HC with MoCA & UPDRS-III (EO); `Pz` CAR recovery & 18-ch physical CAR sensitivity | 64-ch BrainVision, online `Pz` ref (500 → 250 Hz) |

---

## Architecture & Pipeline Modules

1. **Archive Forensics & BIDS Harmonization (`src/multi_cohort_loader.py`, `scripts/44_*`, `scripts/45b_*`, `scripts/52_*`)**
   - Maps raw EDF, BrainVision, BioSemi, and Nihon Kohden channel montages onto a canonical 19-channel 10–20 grid at 250 Hz under common average referencing (plus 18-channel physical CAR and spherical-spline `Pz` sensitivity checks for Study 7).
   - Segments continuous recordings into artifact-screened 4.0 s epochs with clean resting-state block isolation in Study 6 (`ds003490`) and participant- vs. session-level integrity tracking keyed by unique `record_uid` identifiers.
   - Executes SHA-256 byte-level deduplication, EDF header/PSD attenuation profiling, and complete 181-file release accounting on Figshare `4244171`.
2. **Spectral Parameterization & Simulation Suite (`scripts/39_*`, `scripts/44_*`, `scripts/47_*`, `scripts/49_*`)**
   - Parameterizes Hamming-windowed Welch PSDs using `specparam v2.0.0rc7` over interior `[2.0, 30.0] Hz` bounds alongside edge-spanning `[1.0, 40.0] Hz`, a 25-configuration 2D fit-window grid (`[1.0–3.0] × [25.0–45.0] Hz`), and a `[7, 14] Hz`-masked OLS baseline.
   - Verifies full-archive equivalence against stable `fooof v1.1.1` across all `13,927` unique spectra and includes `R² >= 0.80` channel-filtering, gain-scaling (`k ∈ [0.01, 100.0]`), and Monte Carlo spectral leakage simulations.
3. **Sensor-Graph Topologies & Classification Benchmarks (`src/harmonizer_and_graph.py`, `scripts/47_*`, `scripts/49_*`, `scripts/52_*`)**
   - Builds sparse Orthogonal Minimum Spanning Tree (`OMST`) and Phase Lag Index (`PLI`) sensor graphs (`76`-dimensional node feature matrices: regional/spectral periodic theta/delta/alpha residuals, aperiodic exponent `χ`, and topological features) alongside PLI matrix definiteness audits and Euclidean/SPD-conditioned vs. fold-wise `AIRM` Fréchet-mean and Identity Log-Euclidean spatial covariance tangent-space baselines.
   - Evaluates `NormativeGCN` topology variants (`GCN-OMST`, `GCN-Weighted-PLI`, `GCN-Identity`, `GCN-Random-EdgeMatched`, `GCN-Full`), `GCN-OMST-Tuned`, compact `ShallowSpecCNN`, and tuned/fixed classical models (`Tuned LR`, `Ridge`, `Linear SVM`, `RBF SVM`, `RF`, `GBDT`, `Single_Theta`, `Single_Chi`) under stratified `10×5` participant-grouped cross-validation, session-mixed leakage comparisons, and `25%–100%` learning curves.
4. **Equivalence Testing, Meta-Analysis & Cross-Cohort Transfer (`scripts/47_*`, `scripts/49_*`, `scripts/52_*`)**
   - Implements per-contrast `Nadeau & Bengio (2003)` variance estimation, `DerSimonian & Laird (1986)` and `Hartung–Knapp–Sidik–Jonkman (HKSJ)` random-effects pooling and `±0.02 / ±0.04` Holm-corrected `TOST` equivalence tests (`k = 8`, `k = 7` drop shared-control `5b`, `k = 7` excl. `Study 2`, and `k = 6`), subgroup/leave-one-out meta-analyses (`K = 6`, `K = 5`, `k = 4`, `k = 3`), leak-free 50/50 `Split-Target-HC` cross-site and cross-domain transfer across all 20 directed cohort pairs, and paired 4-model / 12-model `max-statistic` permutation regressions for clinical severity scales.

---

## Repository Structure

- `src/` — Core Python modules (`harmonizer_and_graph.py`, `multi_cohort_loader.py`) for 19-channel harmonization, OMST extraction, and `NormativeGCN` models.
- `scripts/` — Sequential preprocessing, forensic auditing, benchmark evaluation, sensitivity testing, figure generation (`51_generate_v6_figures.py`), and deliverable assembly scripts (`60_build_paper2_neuroinformatics_v15.py`).
- `reports/` — Derived CSV audit tables and publication figures (`.png`, `.pdf`) consumed by the figure and document builders.
- `release_artifacts/derived_session_features_733.csv` — Derived `[2.0, 30.0] Hz` features across `733` unique recordings with explicit `session`, `participant_id`, and `record_uid` keys.
- `release_artifacts/cv_fold_indices_split0.csv` — Participant-grouped Split-0 outer CV fold assignments keyed by `record_uid`.
- `release_artifacts/oof_predictions_split0.csv` — Out-of-fold probabilities (`GCN_OMST`, `Tuned_LR`, `RandomForest`) keyed by `record_uid`.
- `release_artifacts/DATA_LICENSES.md` — Layered licensing manifest (`MIT` code / `CC BY 4.0` derivatives / upstream `CC0` & `CC BY 4.0`).
- `release_artifacts/requirements_lock.txt` — Exact pinned Python dependency lockfile.
- `CITATION.cff` — Machine-readable citation metadata.

---

## End-to-End Reproduction Pipeline

```bash
pip install -r release_artifacts/requirements_lock.txt

# 1. Isolate UNM ds003490 pure EO/EC rest & primary Study 1–7 extracted features
python3 scripts/44_rebuild_unm_rest_and_diagnostics.py

# 2. Run core spectral forensics, 105-window grid, 13-model 10x5 CV, leakage, & SPD benchmarks
python3 scripts/47_run_v5_forensics_and_refinements.py

# 3. Run sensitivity & max-stat audits (Study 7 18-ch/Spline, Study 4/6 participant-level,
#    Holm TOST & Excl-S2, fold-wise Frechet check, 181-EDF log, full 13,927 fooof v1.1.1,
#    & paired 4-model max-stat permutations)
python3 scripts/49_run_v6_sensitivities.py --all

# 4. Run extended reviewer remediations (k = 6/7/8 TOST, fold-wise AIRM whitening,
#    tuned GCN / ShallowSpecCNN, GBDT leaf sensitivity, & learning curves)
python3 scripts/52_run_v7_reviewer_remediations.py

# 5. Generate publication Figures 1–4 and S1–S6 (.png, .pdf, .eps)
python3 scripts/51_generate_v6_figures.py

# 6. Build the Neuroinformatics manuscript, Online Resource 1 (Tables S1–S28, Figs. S1–S6),
#    editorial attachments, and run cross-document consistency audits
python3 scripts/60_build_paper2_neuroinformatics_v15.py
```
