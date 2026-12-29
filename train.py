"""Compare the models, tune the best one, test it once and save it.

python train.py --data data/diabetes.csv --output diabetes.joblib
"""

import argparse
from pathlib import Path

import joblib

from diabetes.data import DEFAULT_PATH, DatasetError, load_patients, split_patients
from diabetes.evaluation import compare_models, majority_accuracy, score_on_test, tune_model

DEFAULT_OUTPUT = Path("diabetes.joblib")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH, help="Pima diabetes.csv")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="where to save the model"
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    try:
        patients = load_patients(arguments.data)
    except DatasetError as error:
        raise SystemExit(str(error)) from error

    x_train, x_test, y_train, y_test = split_patients(patients)
    results = compare_models(x_train, y_train)
    print("Cross-validation on the training patients")
    print(results.round(3).to_string(), end="\n\n")

    best = results.index[0]
    search = tune_model(best, x_train, y_train)
    print(f"Tuned {best}: ROC AUC {search.best_score_:.3f} with {search.best_params_}\n")

    print(f"Test on {len(x_test)} unseen patients")
    print(f"  accuracy of 'nobody has diabetes': {majority_accuracy(y_test):.3f}")
    for metric, value in score_on_test(search.best_estimator_, x_test, y_test).items():
        print(f"  {metric}: {value:.3f}")

    joblib.dump(search.best_estimator_, arguments.output)
    print(f"\nModel saved to {arguments.output}")


if __name__ == "__main__":
    main()
