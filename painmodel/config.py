"""Project-wide constants."""

SEED = 42
TOP_K = 20
CV_FOLDS = 5

# Operating point for sensitivity/specificity reporting: specificity of 95%,
# i.e. the ROC point whose false-positive rate is closest to 0.05.
SPECIFICITY_TARGET = 0.95

# Surgical department coding used by the source dataset.
SURGERY_MAP = {
    "General surgery": 0,
    "Gynecology": 1,
    "Obstetrics": 2,
    "Thoracic": 3,
    "Orthopedic surgery": 4,
    "Neurosurgery (spine surgery)": 5,
    "Others": 6,
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "learning_rate": 0.01,
    "max_depth": 3,
    "subsample": 0.5,
    "gamma": 1,
    "alpha": 1,
    "n_estimators": 500,
    "random_state": SEED,
}

N_ESTIMATORS_GRID = (100, 300, 500, 700, 900)
