from pathlib import Path

import pandas as pd
import pytest

from diabetes.data import TARGET, DatasetError, load_patients, split_patients
from diabetes.features import mark_missing


def test_missing_file_and_wrong_columns_are_explained(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="README"):
        load_patients(tmp_path / "diabetes.csv")
    wrong = tmp_path / "wrong.csv"
    pd.DataFrame({"Age": [1]}).to_csv(wrong, index=False)
    with pytest.raises(DatasetError, match="Outcome"):
        load_patients(wrong)


def test_split_is_stratified_and_hides_the_target(patients: pd.DataFrame) -> None:
    x_train, x_test, y_train, y_test = split_patients(patients)
    assert set(x_train.index).isdisjoint(x_test.index)
    assert TARGET not in x_train.columns
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


def test_zero_means_missing_only_where_it_is_impossible(patients: pd.DataFrame) -> None:
    row = patients.head(1).assign(Pregnancies=0, Glucose=0, Insulin=0, BMI=30.5)
    cleaned = mark_missing(row).iloc[0]
    assert cleaned["Pregnancies"] == 0
    assert cleaned["BMI"] == 30.5
    assert pd.isna(cleaned["Glucose"])
    assert pd.isna(cleaned["Insulin"])
    assert row["Glucose"].item() == 0
