"""Loading and splitting the patient list."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "diabetes.csv"
TARGET = "Outcome"
INPUT_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TEST_SIZE = 0.2
SEED = 0


class DatasetError(ValueError):
    """The file is not the Pima Indians diabetes dataset."""


def load_patients(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    if not path.exists():
        raise DatasetError(f"{path} not found. The README explains where to get it.")
    patients = pd.read_csv(path)
    missing = {*INPUT_COLUMNS, TARGET} - set(patients.columns)
    if missing:
        raise DatasetError(f"{path} has no column named {', '.join(sorted(missing))}.")
    return patients


def split_patients(
    patients: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return X_train, X_test, y_train, y_test with the same diabetes rate in both parts."""
    return train_test_split(
        patients[INPUT_COLUMNS],
        patients[TARGET],
        test_size=TEST_SIZE,
        stratify=patients[TARGET],
        random_state=SEED,
    )
