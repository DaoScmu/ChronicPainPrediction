import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from explain_model import cross_validated_contributions, feature_names, generate_explanations
from model_comparison import MODEL_NAMES, Settings, file_hash, load_data, make_model, outside_code_directory, run_experiment
from preprocess import FEATURE_COLUMNS, prepare_data
from stage_analysis import legacy_stage_groups, load_ranking, run_stages


class PreprocessingTests(unittest.TestCase):
    def test_legacy_preprocessing_and_missing_outcomes(self):
        required = set(FEATURE_COLUMNS) | {
            "prePain", "Diab Type1", "Diab Type2", "Diab Unknown",
            "ioOpioAcute", "ioRa", "rrRa", "wRa", "PCS", "PITS", "PRO",
        }
        raw = pd.DataFrame({name: [0, 0, 0] for name in required})
        raw.index.name = "Line"
        raw["SurgeryType"] = ["General surgery", "Others", "Thoracic"]
        raw["PCS"] = [3, np.nan, 3]
        raw["PITS"] = [2, 2, np.nan]
        raw["PRO"] = [3, 3, 3]
        raw.loc[0, "preLoctn"] = np.nan
        raw.loc[0, "ioMEAcuteDose"] = np.nan
        raw.loc[0, "Diab Type1"] = 1
        raw.loc[0, "ioRaType"] = 5
        with self.assertWarnsRegex(RuntimeWarning, "Legacy outcome handling"):
            features, labels = prepare_data(raw)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        self.assertEqual(labels["CPSPF"].tolist(), [1, 0, 0])
        self.assertEqual(labels["PCS"].tolist(), [1, 0, 1])
        self.assertEqual(labels["PITS"].tolist(), [1, 1, 0])
        self.assertEqual(features.loc[0, "preLoctn"], 3)
        self.assertEqual(features.loc[0, "ioMEAcuteDose"], 0)
        self.assertEqual(features.loc[0, "Diabetes"], 1)
        self.assertEqual(features.loc[0, "ioRaType"], 0)
        self.assertEqual(features["SurgeryType"].tolist(), [0, 6, 3])
        raw.loc[0, "SurgeryType"] = "unrecognized"
        with self.assertRaisesRegex(ValueError, "Unknown surgery"):
            prepare_data(raw)

    def test_rejects_misaligned_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features, labels = root / "features.csv", root / "labels.csv"
            pd.DataFrame({"Line": [1, 2], "x": [1, 2]}).to_csv(features, index=False)
            pd.DataFrame({"Line": [2, 1], "CPSPF": [1, 0]}).to_csv(labels, index=False)
            with self.assertRaisesRegex(ValueError, "indices must match"):
                load_data(features, labels, "CPSPF")


class WorkflowTests(unittest.TestCase):
    def test_expanded_parameter_candidates_fit(self):
        x, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=8)
        candidates = {
            "LR": {"model__C": 5000},
            "RF": {
                "model__n_estimators": 800, "model__max_depth": 30,
                "model__min_samples_split": 20, "model__min_samples_leaf": 20,
                "model__max_features": "log2",
            },
            "NN": {
                "model__hidden_layer_sizes": (100, 50, 25), "model__alpha": 2e-6,
                "model__learning_rate_init": 0.02,
            },
            "SVM": {"model__C": 500, "model__gamma": 5e-5},
            "XGBoost": {
                "model__n_estimators": 800, "model__max_depth": 6,
                "model__learning_rate": 0.25, "model__subsample": 0.5,
                "model__colsample_bytree": 0.5, "model__min_child_weight": 10,
                "model__gamma": 5, "model__reg_lambda": 50,
                "model__reg_alpha": 1, "model__scale_pos_weight": 15,
            },
        }
        for name, parameters in candidates.items():
            with self.subTest(model=name):
                model, search_space = make_model(name, 42)
                for parameter, value in parameters.items():
                    options = search_space[parameter]
                    if hasattr(options, "support"):
                        lower, upper = options.support()
                        self.assertLessEqual(lower, value)
                        self.assertLessEqual(value, upper)
                    else:
                        self.assertIn(value, options)
                model.set_params(**parameters).fit(x, y)
                prediction = model.decision_function(x) if name == "SVM" else model.predict_proba(x)
                self.assertTrue(np.isfinite(prediction).all())

    def test_all_comparison_models(self):
        x, y = make_classification(
            n_samples=120, n_features=6, n_informative=4, weights=[0.7, 0.3], random_state=8
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features_path, labels_path = root / "features.csv", root / "labels.csv"
            features = pd.DataFrame(x)
            features.index.name = "Line"
            features.to_csv(features_path)
            pd.DataFrame({"CPSPF": y}, index=features.index).to_csv(labels_path)
            settings = Settings(outer_folds=2, inner_folds=2, iterations=1, jobs=2)
            output = root / "comparison"
            run_experiment(features_path, labels_path, output, settings)
            summary = pd.read_csv(output / "summary.csv")
            self.assertEqual(set(summary["model"]), set(MODEL_NAMES))
            self.assertEqual(len(list((output / "folds").glob("*.json"))), 10)

    def test_legacy_grouping_and_pickle_consent(self):
        selected = FEATURE_COLUMNS[:10] + FEATURE_COLUMNS[28:33] + FEATURE_COLUMNS[33:38]
        groups = legacy_stage_groups(FEATURE_COLUMNS, selected)
        self.assertEqual(len(groups["pre"]), 10)
        self.assertEqual(len(groups["in"]), 5)
        self.assertIn("prophNOPAAnzahl", groups["after"])
        self.assertEqual(groups["all"], selected)
        with self.assertRaisesRegex(ValueError, "original order"):
            legacy_stage_groups(FEATURE_COLUMNS[::-1], selected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pkl"
            with path.open("wb") as stream:
                pickle.dump({"CPSPF": selected}, stream)
            with self.assertRaisesRegex(ValueError, "Pickle files execute code"):
                load_ranking(path)
            self.assertEqual(load_ranking(path, trust_pickle=True), selected)

    def test_comparison_explanation_and_stages(self):
        x, y = make_classification(
            n_samples=120, n_features=len(FEATURE_COLUMNS), n_informative=10,
            weights=[0.7, 0.3], random_state=7,
        )
        x[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features_path, labels_path = root / "features.csv", root / "labels.csv"
            frame = pd.DataFrame(x, columns=FEATURE_COLUMNS)
            frame.index.name = "Line"
            frame.to_csv(features_path)
            pd.DataFrame({"CPSPF": y}, index=frame.index).to_csv(labels_path)
            settings = Settings(
                outer_folds=2, inner_folds=2, iterations=1, jobs=1, models=("XGBoost",)
            )
            comparison = root / "comparison"
            run_experiment(features_path, labels_path, comparison, settings)
            result = json.loads((comparison / "folds" / "XGBoost_fold1.json").read_text())
            self.assertEqual(len(result["candidates"]), 1)
            predictions = pd.read_csv(comparison / "oof_predictions.csv")
            self.assertTrue(predictions["XGBoost"].notna().all())
            self.assertTrue((comparison / "roc_mean_folds.pdf").is_file())
            run_experiment(features_path, labels_path, comparison, settings, resume=True)

            features, contributions = cross_validated_contributions(
                features_path, labels_path, comparison, "CPSPF"
            )
            self.assertEqual(contributions.shape, features.shape)
            self.assertTrue(np.isfinite(contributions).all())
            explained = root / "explanations"
            generate_explanations(
                features, contributions, feature_names(features, None), explained, "CPSPF",
                {
                    "target": "CPSPF",
                    "feature_sha256": file_hash(features_path),
                    "label_sha256": file_hash(labels_path),
                },
            )
            self.assertEqual(len(pd.read_csv(explained / "top20_features.csv")), 20)
            self.assertTrue((explained / "shap_summary.pdf").is_file())
            self.assertTrue((explained / "shap_top20_dependence.pdf").is_file())

            selected = FEATURE_COLUMNS[:10] + FEATURE_COLUMNS[28:33] + FEATURE_COLUMNS[33:38]
            ranking_dir = root / "ranking"
            ranking_dir.mkdir()
            ranking = ranking_dir / "ranking.csv"
            pd.DataFrame({"feature": selected}).to_csv(ranking, index=False)
            (ranking_dir / "explanation_manifest.json").write_text(json.dumps({
                "target": "CPSPF",
                "feature_sha256": file_hash(features_path),
                "label_sha256": file_hash(labels_path),
                "ranking_sha256": file_hash(ranking),
            }), encoding="utf-8")
            stages = root / "stages"
            run_stages(features_path, labels_path, ranking, stages, settings)
            self.assertEqual(
                {path.name for path in stages.iterdir()},
                {"pre", "in", "after", "pre_in", "pre_after", "in_after", "all"},
            )
            stage_manifest = json.loads((stages / "in" / "manifest.json").read_text())
            self.assertEqual(stage_manifest["feature_columns"], FEATURE_COLUMNS[28:33])
            pd.DataFrame({"feature": selected[::-1]}).to_csv(ranking, index=False)
            with self.assertRaisesRegex(ValueError, "Ranking CSV differs"):
                run_stages(features_path, labels_path, ranking, root / "tampered", settings)

            frame.iloc[1, 0] += 1
            frame.to_csv(features_path)
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                run_experiment(features_path, labels_path, comparison, settings, resume=True)

    def test_output_guard(self):
        with self.assertRaisesRegex(ValueError, "outside the code directory"):
            outside_code_directory(Path(__file__).parent / "output")


if __name__ == "__main__":
    unittest.main()
