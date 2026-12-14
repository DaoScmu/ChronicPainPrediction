# Data directory

This directory is empty by design: **no patient-level data are distributed with
this repository.**

Expected files when you run the pipeline:

| File | Content |
|---|---|
| `synth_X.csv`, `synth_y.csv` | synthetic data produced by `scripts/make_synthetic.py` |
| `my.csv`, `myy.csv` | real study data, if you have data-use approval (not committed) |

## Feature table

One row per patient; the first column is `Line` (patient identifier) and is used
as the index. The 61 feature names are listed in `painmodel/columns.txt` and must
match exactly, including spaces (e.g. `Intrfr Outbed`, `Intrf sleep`, `%time`).

`SurgeryType` is an integer code (0–6) rather than a string; the mapping is in
`painmodel.config.SURGERY_MAP`.

## Label table

Shares the `Line` index with the feature table and contains either:

* `CPSPF` (0/1), or
* `PCS`, `PITS`, `PRO` sub-scores, from which `CPSPF` is derived as
  `PCS >= 3 and PITS >= 2 and PRO >= 3` (`painmodel.data.derive_cpspf`).

## Missing values

Missing entries are left empty and handled by mean imputation after
standardisation. In the source cohort, intraoperative dose and duration variables
carry the highest missingness (roughly 17–25%).

## Synthetic data

```bash
python scripts/make_synthetic.py --n 600 --seed 42
```

The generator reproduces the schema, the missingness pattern and a plausible
label prevalence. It is intended for smoke tests and continuous integration
only; results obtained on it have no clinical meaning.
