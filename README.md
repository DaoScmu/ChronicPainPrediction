# Chronic Post-Surgical Pain (CPSP) Prediction

English | [简体中文](README.zh-CN.md)

Reference implementation of a CPSP modelling pipeline: SHAP-based feature
selection, hyper-parameter tuning, a calibrated XGBoost classifier, and
cross-validated evaluation at a fixed specificity operating point.

This repository contains the **training and evaluation** code only. No clinical
data are included and no deployment interface is provided. It is written for
anyone who cannot access the study cohort: point the scripts at your own table
with the same schema and the whole pipeline runs unchanged. A schema-compatible
synthetic generator is included so the code can be exercised end to end before
any real data are available.

## 1. What the pipeline does

1. **Load** a feature table and a label table sharing the same patient index;
   `CPSPF` is used directly when present, otherwise derived from the `PCS`,
   `PITS` and `PRO` sub-scores (`PCS >= 3 and PITS >= 2 and PRO >= 3`).
2. **Compare the five classifiers on all candidate predictors** — logistic
   regression, random forest, multilayer perceptron, RBF support vector machine
   and XGBoost, each rebuilt and tuned per fold on an identical split list over
   all 61 variables. This baseline comparison happens before any shortlist exists.
3. **Rank the candidates by SHAP** — a reference XGBoost is fitted per fold on
   all 61 variables (that fold's training part only); TreeSHAP values are reduced
   to `|SHAP|` summed per variable and accumulated across the five folds into a
   single ranking, and the top-k (20 by default) are taken **once** and stay
   fixed for everything downstream, so the shortlist does not depend on a single
   split.
4. **Fit and evaluate the classifier on that shortlist** — 5-fold stratified
   cross-validation over the retained variables, tuning inside each fold when
   asked to, then calibrating probabilities.
5. **Export** a self-contained bundle (classifier + preprocessor + feature list)
   from the full-data fit, so a later evaluation or scoring run applies the exact
   transformation and feature order used in training.

## 2. Method

| Stage | Implementation |
|---|---|
| Candidate predictors | 61 perioperative variables (preoperative, intraoperative, POD1) — `painmodel/columns.txt` |
| Model comparison | LR, RF, MLP, SVM and XGBoost on identical splits over all candidate predictors (`painmodel/models.py`, `scripts/run_compare.py`) |
| Feature selection | TreeSHAP from a reference XGBoost fitted on all 61 candidates per fold's training part; \|SHAP\| summed per variable and accumulated across folds into one ranking; top 20 taken once (`painmodel/features.py`) |
| Classifier (on the shortlist) | XGBoost, `learning_rate=0.01`, `max_depth=3`, `subsample=0.5`, `gamma=1`, `alpha=1`, `n_estimators=500`, `random_state=42` |
| Hyper-parameter tuning | Inner grid search per outer fold over conventional ranges — `painmodel/config.py::PARAM_GRID`, applied by `painmodel/models.py::make_search` |
| Probability calibration | `CalibratedClassifierCV(cv="prefit")`, Platt scaling by default, isotonic optional |
| Evaluation | 5-fold stratified CV: AUROC, ACC, F1, precision, sensitivity and specificity |

## 3. Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                    # optional, for the painmodel package
```

Python >= 3.10. Verified with numpy 1.26.4, pandas 2.1.4, scipy 1.11.4,
scikit-learn 1.3.2, xgboost 1.7.6, shap 0.42.1.

## 4. Data contract

Input files are two CSVs sharing the same index (column `Line`):

* **Feature table** — one row per patient, 61 columns named exactly as in
  `painmodel/columns.txt`. `SurgeryType` is coded 0–6 (`painmodel.config.SURGERY_MAP`).
* **Label table** — must contain `CPSPF`, or the sub-scores `PCS`, `PITS`, `PRO`
  from which `CPSPF` is derived.

Preprocessing is standardisation followed by mean imputation, in that order.
`StandardScaler` ignores NaN when computing moments, and the imputer is fitted
on the standardised scale; the order is fixed in `painmodel.data.Preprocessor`
and is applied identically at training and inference time, so a bundle scored on
a new patient goes through the same transformation the model was trained on.

## 5. Quick start

```bash
python scripts/make_synthetic.py --n 600      # writes datas/synth_X.csv, datas/synth_y.csv
python scripts/run_compare.py                 # five classifiers  -> out/model_comparison.csv
python scripts/run_cv.py                      # shortlist + CV    -> out/cv_metrics.csv
python scripts/run_final.py                   # full fit          -> models/model.pkl
pytest -q                                     # pipeline tests
```

Add `--tune` to `run_cv.py` or `run_final.py` to switch the classifier from the
configured hyper-parameters to an inner grid search; `run_compare.py` tunes every
model by default and accepts `--no-tune` to disable it. It compares on all
candidate predictors; pass `--top-k 20` to compare on the SHAP shortlist instead.

To use your own data, point `--x/--y` at your files; everything else is unchanged:

```bash
python scripts/run_cv.py --x datas/my.csv --y datas/myy.csv --target CPSPF --tune
python scripts/run_final.py --x datas/my.csv --y datas/myy.csv --out models/model.pkl --tune
```

## 6. Outputs

| Artefact | Contents |
|---|---|
| `out/shap_ranking.csv` | One row per candidate predictor, single column `importance` (summed \|SHAP\| over folds), sorted descending |
| `out/selected_features.txt` | The retained feature names in rank order, one per line; feed back with `--features-file` |
| `out/cv_metrics.csv` | One row per fold, columns `AUROC`, `ACC`, `F1`, `Precision`, `Sensitivity`, `Specificity` |
| `out/model_comparison.csv` | Same metric columns, indexed by `(fold, model)` — one block per classifier on the shared splits, over all candidate predictors unless `--top-k` is given |
| `out/best_params.csv` | One row per `(fold, model)` giving the hyper-parameters the inner search selected |
| `models/model.pkl` | Bundle with `model` (calibrated classifier), `preprocessor` and `features`; reopen with `painmodel.model.load_bundle` |

Metric scripts also print the mean and 95% confidence interval across folds to
stdout, using a t distribution over the per-fold values.

To score new patients, rebuild the transformation from the bundle and call the
same prediction helper used during evaluation:

```python
from painmodel.model import load_bundle, predict_proba

bundle = load_bundle("models/model.pkl")
X_new = my_frame[bundle["features"]]
prob = predict_proba(bundle["model"], bundle["preprocessor"].transform(X_new))
```

## 7. Layout

```
painmodel/
  config.py      constants, surgery coding, XGBoost hyper-parameters, PARAM_GRID
  data.py        loading, CPSP phenotype rule, Preprocessor
  features.py    SHAP ranking and top-k selection
  model.py       classifier, calibration, bundle persistence
  models.py      LR / RF / MLP / SVM / XGBoost and the tuning wrapper
  evaluate.py    fold metrics, model comparison, summary with confidence intervals
  synthetic.py   schema-compatible synthetic data generator
scripts/         run_cv.py, run_compare.py, run_final.py, make_synthetic.py
tests/           pipeline tests on synthetic data
datas/           data directory (contents are not versioned)
```

## 8. Reporting convention

Sensitivity and specificity are reported at a **fixed specificity of 95%**: on
the ROC curve, the point whose false-positive rate is closest to 0.05 is used,
rather than a probability cut-off of 0.5. Values are therefore not comparable to
threshold-free summaries, and `painmodel.evaluate.point_metrics` is the single
implementation used everywhere — including the comparison across classifiers.

## 9. Reproducibility

`random_state=42` throughout. The CV split, the preprocessing, the grid search
and the calibration are all fitted inside each fold, so no test information
reaches training or model selection. The SHAP ranking is produced once, by
accumulating `|SHAP|` over the five reference models, so the shortlist is not
tied to a single split. CPU only: XGBoost builds histograms on the CPU, so the
results do not depend on GPU availability.

## 10. Data availability and ethics

No patient-level data are distributed with this repository. `painmodel.synthetic`
generates data with the same schema, missingness pattern and prevalence purely so
that the pipeline can be executed end to end; it carries no clinical information
and must not be used for inference. Access to the study cohort requires ethics
approval and a data-use agreement.

Reported performance from a single-centre cohort does not transfer to another
hospital without external validation, and the outputs here describe how a model
is built and evaluated — not how it should be used at the bedside.

## 11. Licence and citation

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
