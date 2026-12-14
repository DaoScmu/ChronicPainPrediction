# Chronic Post-Surgical Pain (CPSP) Prediction

Open-source reference implementation of the modelling pipeline: SHAP-based
feature selection, a calibrated XGBoost classifier, and cross-validated
evaluation at a fixed specificity operating point.

This repository contains the **training and evaluation** code only. No clinical
data are included and no deployment interface is provided.

## 1. Method

| Stage | Implementation |
|---|---|
| Candidate predictors | 61 perioperative variables (preoperative, intraoperative, POD1) — `painmodel/columns.txt` |
| Feature selection | XGBoost fitted inside each CV fold; features ranked by summed \|SHAP\|; top 20 retained (`painmodel/features.py`) |
| Classifier | XGBoost, `learning_rate=0.01`, `max_depth=3`, `subsample=0.5`, `gamma=1`, `alpha=1`, `n_estimators=500`, `random_state=42` |
| Probability calibration | `CalibratedClassifierCV(cv="prefit")`, Platt scaling by default, isotonic optional |
| Evaluation | 5-fold stratified CV: AUROC, ACC, F1, precision, sensitivity and specificity |
| Model comparison | LR, RF, MLP, SVM and XGBoost on identical splits (`painmodel/models.py`, `scripts/run_compare.py`) |
| Interpretation | TreeSHAP values per patient (force plot) |

`CPSPF` is defined as `PCS >= 3 and PITS >= 2 and PRO >= 3`; the rule is
implemented in `painmodel.data.derive_cpspf` and can be applied to the raw
sub-scores if the label column is absent.

## 2. Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                    # optional, for the painmodel package
```

Python >= 3.10. Verified with numpy 1.26.4, pandas 2.1.4, scipy 1.11.4,
scikit-learn 1.3.2, xgboost 1.7.6, shap 0.42.1.

## 3. Data contract

Input files are two CSVs sharing the same index (column `Line`):

* **Feature table** — one row per patient, 61 columns named exactly as in
  `painmodel/columns.txt`. `SurgeryType` is coded 0–6 (`painmodel.config.SURGERY_MAP`).
* **Label table** — must contain `CPSPF`, or the sub-scores `PCS`, `PITS`, `PRO`
  from which `CPSPF` is derived.

Preprocessing is standardisation followed by mean imputation, in that order.
`StandardScaler` ignores NaN when computing moments, and the imputer is fitted
on the standardised scale; the order is fixed in `painmodel.data.Preprocessor`
and is applied identically at training and inference time.

## 4. Quick start

```bash
python scripts/make_synthetic.py --n 600      # writes datas/synth_X.csv, datas/synth_y.csv
python scripts/run_cv.py                      # 5-fold CV -> out/cv_metrics.csv
python scripts/run_compare.py                 # LR/RF/NN/SVM/XGB -> out/model_comparison.csv
python scripts/run_final.py                   # full fit      -> models/model.pkl
pytest -q                                     # pipeline tests
```

To use real data, point `--x/--y` at your own files; everything else is unchanged:

```bash
python scripts/run_cv.py --x datas/my.csv --y datas/myy.csv --target CPSPF
python scripts/run_final.py --x datas/my.csv --y datas/myy.csv --out models/model.pkl
```

Artefacts: `out/shap_ranking.csv`, `out/selected_features.txt`,
`out/cv_metrics.csv`, `out/model_comparison.csv`, `models/model.pkl`
(model + preprocessor + feature list).

## 5. Layout

```
painmodel/
  config.py      constants, surgery coding, XGBoost hyper-parameters
  data.py        loading, CPSP phenotype rule, Preprocessor
  features.py    SHAP ranking and top-k selection
  model.py       classifier, calibration, bundle persistence
  models.py      LR / RF / MLP / SVM / XGBoost used in the comparison
  evaluate.py    fold metrics, model comparison, summary with confidence intervals
  synthetic.py   schema-compatible synthetic data generator
scripts/         run_cv.py, run_compare.py, run_final.py, make_synthetic.py
tests/           pipeline tests on synthetic data
datas/           data directory (contents are not versioned)
```

## 6. Reporting convention

Sensitivity and specificity are reported at a **fixed specificity of 95%**: on
the ROC curve, the point whose false-positive rate is closest to 0.05 is used,
rather than a probability cut-off of 0.5. Values are therefore not comparable to
threshold-free summaries, and `painmodel.evaluate.point_metrics` is the single
implementation used everywhere.

## 7. Reproducibility

`random_state=42` throughout; the CV split, preprocessing and calibration are
fitted inside each fold, so no test information leaks into training. The SHAP
ranking is likewise computed per fold and summed, so the selected features do
not depend on a single split. CPU only; no GPU-specific XGBoost setting is used.

### Note on the model comparison

The five classifiers in `painmodel/models.py` are instantiated with library
defaults, which is what this repository runs. The original experiment additionally
tuned the multilayer perceptron (`hidden_layer_sizes` from 10 to 110 in steps of
20) and, to a lesser degree, regularisation for the logistic regression, through
an inner grid search on every outer fold. Absolute scores therefore differ for
those two models; random forest, SVM and XGBoost are insensitive to this and
agree with the published table to within 0.011 AUROC (the remaining gap comes
from CPU histogram building versus the original `tree_method="gpu_hist"`).

If you need the tuned protocol, wrap the estimator in
`sklearn.model_selection.GridSearchCV` inside `compare_models`; the outer splits
are created once and reused, so the comparison stays paired.

## 8. Data availability and ethics

No patient-level data are distributed with this repository. `painmodel.synthetic`
generates data with the same schema, missingness pattern and prevalence purely so
that the pipeline can be executed end to end; it carries no clinical information
and must not be used for inference. Access to the study cohort requires ethics
approval and a data-use agreement.

## 9. Licence and citation

Released under the **MIT Licence** (see `LICENSE`): academic and commercial reuse
is permitted with attribution, and the software is provided without warranty of
any kind. It is a research implementation, not a medical device, and must not be
used as the sole basis for clinical decisions.

Citation metadata is in `CITATION.cff`, from which GitHub renders a "Cite this
repository" button:

```bibtex
@software{cpsp_prediction_2026,
  title   = {CPSP Prediction: SHAP-based Feature Selection with a Calibrated XGBoost Model},
  author  = {Dao},
  year    = {2026},
  version = {1.0.0},
  license = {MIT}
}
```
