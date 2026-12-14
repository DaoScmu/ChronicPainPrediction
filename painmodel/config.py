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

# Internal grid-search spaces, one entry per compared classifier. The search runs
# with cross-validation inside every outer fold, so tuning never sees the test
# fold. The ranges below are the conventional ones for each estimator; narrow or
# widen them for your own cohort. A classifier missing from this mapping is
# fitted with its factory settings only.
PARAM_GRID = {
    "LR": {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"],
    },
    "RF": {
        "n_estimators": [100, 300, 500],
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [1, 3],
    },
    "NN": {
        "hidden_layer_sizes": [(10,), (30,), (50,), (70,), (90,), (110,)],
        "alpha": [0.0001, 0.001, 0.01],
    },
    "SVM": {
        "C": [0.1, 1.0, 10.0, 100.0],
        "gamma": ["scale", 0.01, 0.001],
    },
    "XGB": {
        "n_estimators": list(N_ESTIMATORS_GRID),
        "max_depth": [3, 5],
        "learning_rate": [0.01, 0.1],
    },
}
