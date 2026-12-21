import argparse
import warnings
from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "sex", "age", "BMI", "ASA", "preNRS", "preLoctn", "baME",
    "Reason Opioid", "Alcohol", "Smoker", "Substance", "Cancer",
    "Hypertension", "Coro1ry", "Livercirr", "Giulcer", "Bowel",
    "Asthma", "Sleepapnoe", "COPD", "Fibromyalgia", "Corticosteroid",
    "Multitrauma", "Othrsurgery", "Renal", "Diabetes", "Affective", "Schizo",
    "Min", "SurgeryType", "ioMEAcuteDose", "ioMEProph", "ioRmfntnlDose",
    "rrME", "wME", "prophNOPAAnzahl", "rrNOPAzahl", "wNOPAzahl",
    "ioRaType", "rrRaType", "wRaType", "oMaxpain", "oMinpain", "%time",
    "Intrf rInbed", "Breath-cough", "Intrf sleep", "left bed", "Intrfr Outbed",
    "Anxious", "Helpless", "Relief", "desire more Treat", "oTrtInfo",
    "oSatisf", "oSatisfjn", "oAlwpart", "Dizziness", "Drowsiness", "Itch", "Nausea",
]

SURGERY_CODES = {
    "Others": 6,
    "Neurosurgery (spine surgery)": 5,
    "Gynecology": 1,
    "General surgery": 0,
    "Thoracic": 3,
    "Obstetrics": 2,
    "Orthopedic surgery": 4,
}


def prepare_data(raw):
    required = set(FEATURE_COLUMNS) | {
        "prePain", "Diab Type1", "Diab Type2", "Diab Unknown",
        "ioOpioAcute", "ioRa", "rrRa", "wRa", "PCS", "PITS", "PRO",
    }
    missing_columns = sorted(required - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Raw data is missing required columns: {missing_columns}")
    if not raw.index.is_unique:
        raise ValueError("Line indices must be unique")
    data = raw.copy()
    data.loc[(data["prePain"] == 0) & data["preLoctn"].isna(), "preLoctn"] = 3
    diabetes = data["Diab Type1"] + data["Diab Type2"] + data["Diab Unknown"]
    data.loc[diabetes == 0, "Diabetes"] = 0
    data.loc[diabetes > 0, "Diabetes"] = 1
    data.loc[(data["ioOpioAcute"] == 0) & data["ioMEAcuteDose"].isna(), "ioMEAcuteDose"] = 0
    for indicator, kind in (("ioRa", "ioRaType"), ("rrRa", "rrRaType"), ("wRa", "wRaType")):
        data.loc[data[indicator] == 0, kind] = 0

    unknown = data["SurgeryType"].notna() & ~data["SurgeryType"].isin(SURGERY_CODES)
    if unknown.any():
        raise ValueError(f"Unknown surgery categories: {data.loc[unknown, 'SurgeryType'].unique().tolist()}")
    data["SurgeryType"] = data["SurgeryType"].map(SURGERY_CODES)
    outcomes = data[["PCS", "PITS", "PRO"]]
    missing = outcomes.isna().sum()
    if missing.any():
        warnings.warn(
            "Legacy outcome handling is active: missing values make the relevant "
            f"threshold comparison false. Missing counts: {missing.to_dict()}",
            RuntimeWarning,
            stacklevel=2,
        )
    pcs = data["PCS"] >= 3
    pits = data["PITS"] >= 2
    pro = data["PRO"] >= 3
    labels = pd.DataFrame(
        {"CPSPF": (pcs & pits & pro).astype(int), "PCS": pcs.astype(int),
         "PITS": pits.astype(int), "PRO": pro.astype(int)},
        index=data.index,
    )
    return data.loc[:, FEATURE_COLUMNS], labels


def main():
    parser = argparse.ArgumentParser(description="Prepare features and outcomes using the original data rules.")
    parser.add_argument("--raw", type=Path, required=True, help="Raw CSV with a Line column")
    parser.add_argument("--features-out", type=Path, required=True)
    parser.add_argument("--labels-out", type=Path, required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    destinations = [args.features_out.resolve(), args.labels_out.resolve()]
    if len(set(destinations + [args.raw.resolve()])) != 3:
        raise ValueError("Input and output paths must be different")
    for destination in destinations:
        if destination == code or code in destination.parents:
            raise ValueError("Outputs must be outside the code directory")
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite: {destination}")
        if not destination.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {destination.parent}")
    raw = pd.read_csv(args.raw, index_col="Line")
    features, labels = prepare_data(raw)
    features.to_csv(destinations[0])
    labels.to_csv(destinations[1])
    print(f"Saved {len(features)} rows and {features.shape[1]} features")


if __name__ == "__main__":
    main()
