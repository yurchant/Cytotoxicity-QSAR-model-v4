# MCF-7 QSAR model v4 (RF + HistGradientBoosting ensemble)

Predict MCF-7 breast-cancer cytotoxicity (IC50, µM) from molecular structure.

Ensemble of Random Forest and Histogram Gradient Boosting trained on **56,554**
structure–activity pairs from two public sources:

| Source | Endpoint | Compounds |
|---|---|---|
| ChEMBL (MCF-7 assays, 72 h IC50, caps removed) | IC50, 72 h | 15,719 |
| NCI DTP NCI-60 (MCF-7 GI50, 48 h SRB, via CellMiner v2.16) | GI50, 48 h | 40,834 |
| CHNQD-00824 anchor | IC50, 72 h | 1 |

Features: 2048 Morgan counts (radius 2) + 214 RDKit descriptors + 2 endpoint flags.
Uncertainty: Mondrian conformal 90% intervals; applicability domain (AD) = mean
binary Tanimoto (Morgan r=2) to 5 nearest training neighbours ≥ 0.35.

Validation (scaffold-based splits, Bemis–Murcko): R² = 0.512 (RMSE 0.761 pIC50);
random split R² = 0.621. External checks: 9 published fungal metabolites — mean
error 0.68 log units (7/9 intervals cover); 7 *Aspergillus candidus* p-terphenyls
measured after prediction — 0.51 log units (7/7 cover); 8 paxilline-type indole
diterpenes — 0.095 log units (8/8 cover).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # scikit-learn==1.9.1 is pinned (pickle compatibility)
python download_model.py          # fetches model/mcf7_model_v4.joblib (~276 MB)
```

## Usage

```bash
python predict_v4.py input.csv --smiles-col smiles --name-col compound -o predictions.csv
```

Options: `--gi50` / `--48h` switch the endpoint flags (default `[0, 0]` = IC50, 72 h,
comparable with published MCF-7 IC50 values). Output columns: `v4_pred_uM`,
`v4_CI90_lo_uM`, `v4_CI90_hi_uM`, `v4_AD_tanimoto5`, `v4_in_AD`.

## Verify your installation

```bash
python predict_v4.py example_input.csv --name-col compound -o example_output.csv
```

Expected: 4/4 compounds predicted, 1/4 in AD; vismione E = 10.3 µM
(see `example_reference.csv`).

## Repository layout

```
├── predict_v4.py            # CLI prediction script
├── download_model.py        # one-time model download (release asset / LFS)
├── requirements.txt
├── example_input.csv        # asperindole series
├── example_reference.csv    # expected outputs
└── model/
    ├── training_features_v4.npz     # training matrix for AD (56,554 × 2,264)
    ├── model_metadata_v4.json       # full provenance and validation metrics
    └── mcf7_model_v4.joblib         # {"rf": ..., "gb": ...} — via download_model.py
```

## Caveats

- Predictions are **general cytotoxicity**, not ER-dependent activity.
- Out-of-AD predictions carry wide intervals (half-width 1.251 log units) —
  screening hypotheses, not potencies.
- The training set is skewed toward weak compounds; accuracy is best in the
  low-micromolar range.

## Citation

If you use this model, please cite the originating study (A. candidus metabolites
QSAR project; add the manuscript reference here) as well as ChEMBL and the NCI DTP
as data sources.
You may contact authors via yurchenkoan@piboc.dvo.ru (Dr. Anton Yurchenko)

## License

MIT — see [LICENSE](LICENSE).
