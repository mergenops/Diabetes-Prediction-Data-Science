"""Download the dataset from OpenML into data/diabetes.csv.

python download_data.py
"""

import socket

from sklearn.datasets import fetch_openml

from diabetes.data import DEFAULT_PATH, INPUT_COLUMNS, TARGET

OPENML_ID = 37
OPENML_COLUMNS = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"]
POSITIVE = "tested_positive"
TIMEOUT_SECONDS = 30


def main() -> None:
    socket.setdefaulttimeout(TIMEOUT_SECONDS)
    dataset = fetch_openml(data_id=OPENML_ID, as_frame=True)
    patients = dataset.data[OPENML_COLUMNS].set_axis(INPUT_COLUMNS, axis=1)
    patients[TARGET] = (dataset.target == POSITIVE).astype(int)
    DEFAULT_PATH.parent.mkdir(exist_ok=True)
    patients.to_csv(DEFAULT_PATH, index=False)
    print(f"{len(patients)} patients saved to {DEFAULT_PATH}")


if __name__ == "__main__":
    main()
