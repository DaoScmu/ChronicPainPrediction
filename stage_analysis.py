import argparse
import json
import pickle
import sys
from pathlib import Path

from model_comparison import Settings, file_hash, load_data, outside_code_directory, run_experiment
from preprocess import FEATURE_COLUMNS

import pandas as pd


def load_ranking(path, trust_pickle=False):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        ranking = pd.read_csv(path)
        if "feature" not in ranking.columns:
            raise ValueError("Ranking CSV must have a 'feature' column")
        selected = ranking["feature"].tolist()
    elif path.suffix.lower() == ".pkl":
        if not trust_pickle:
            raise ValueError("Pickle files execute code when loaded; use --trust-legacy-pickle only for a trusted file")
        with path.open("rb") as stream:
            selected = list(pickle.load(stream)["CPSPF"])
    else:
        raise ValueError("Ranking must be a CSV or trusted legacy .pkl file")
    if len(selected) != 20 or any(not isinstance(item, str) for item in selected) or len(set(selected)) != 20:
        raise ValueError("The ranking must contain exactly 20 distinct feature names")
    return selected


def legacy_stage_groups(columns, selected):
    if list(columns) != FEATURE_COLUMNS:
        raise ValueError("Legacy stage analysis requires the original 61 feature columns in their original order")
    missing = [feature for feature in selected if feature not in columns]
    if missing:
        raise ValueError(f"Ranking contains unknown features: {missing}")
    parts = {
        "pre": set(columns[:28]),
        "in": set(columns[28:33]),
        "after": set(columns[33:61]),
    }
    choices = {
        "pre": ("pre",),
        "in": ("in",),
        "after": ("after",),
        "pre_in": ("pre", "in"),
        "pre_after": ("pre", "after"),
        "in_after": ("in", "after"),
        "all": ("pre", "in", "after"),
    }
    result = {
        name: [feature for feature in selected if any(feature in parts[group] for group in groups)]
        for name, groups in choices.items()
    }
    empty = [name for name, features in result.items() if not features]
    if empty:
        raise ValueError(f"The selected top 20 contain no features for stages: {empty}")
    return result


def run_stages(features_path, labels_path, ranking_path, output, settings, resume=False, trust_pickle=False):
    if settings.models != ("XGBoost",):
        raise ValueError("Legacy stage comparison supports XGBoost only")
    features, _ = load_data(features_path, labels_path, settings.target)
    selected = load_ranking(ranking_path, trust_pickle=trust_pickle)
    groups = legacy_stage_groups(features.columns, selected)
    explanation_manifest = Path(ranking_path).parent / "explanation_manifest.json"
    if Path(ranking_path).suffix.lower() == ".csv" and explanation_manifest.exists():
        provenance = json.loads(explanation_manifest.read_text(encoding="utf-8"))
        if provenance["target"] != "CPSPF":
            raise ValueError("Legacy stage analysis requires a ranking for CPSPF")
        if provenance["feature_sha256"] != file_hash(Path(features_path)):
            raise ValueError("Ranking and stage comparison use different feature data")
        if provenance["label_sha256"] != file_hash(Path(labels_path)):
            raise ValueError("Ranking and stage comparison use different label data")
        if provenance.get("ranking_sha256") != file_hash(Path(ranking_path)):
            raise ValueError("Ranking CSV differs from its explanation manifest")
    else:
        print("WARNING: ranking provenance cannot be verified against the supplied data", file=sys.stderr)
    output = outside_code_directory(output)
    print(
        "WARNING: legacy global top-20 selection leaks information across validation folds; "
        "the original positional 'after' group also contains some intraoperative features. "
        "These results are for historical comparison, not unbiased performance estimation.",
        file=sys.stderr,
        flush=True,
    )
    for stage, columns in groups.items():
        print(f"Stage {stage}: {len(columns)} features", flush=True)
        run_experiment(
            features_path,
            labels_path,
            output / stage,
            settings,
            resume=resume,
            feature_names=columns,
            metadata={
                "mode": "legacy_global_top20",
                "stage": stage,
                "ranking_sha256": file_hash(Path(ranking_path)),
                "stage_script_sha256": file_hash(Path(__file__)),
            },
        )


def main():
    parser = argparse.ArgumentParser(description="Reproduce the legacy top-20 stage grouping.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, required=True, help="Top-20 CSV or trusted historical pickle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=("CPSPF", "PCS", "PITS", "PRO"), default="CPSPF")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trust-legacy-pickle", action="store_true")
    args = parser.parse_args()
    settings = Settings(target=args.target, iterations=args.iterations, jobs=args.jobs, models=("XGBoost",))
    run_stages(
        args.features,
        args.labels,
        args.ranking,
        args.output,
        settings,
        resume=args.resume,
        trust_pickle=args.trust_legacy_pickle,
    )


if __name__ == "__main__":
    main()
