# Diabetes Prediction

Predicts diabetes from routine measurements with scikit-learn, and measures the result on patients
that the model has never seen. The dataset holds 768 women of Pima Indian heritage.

The analysis with all charts is in [diabetes-prediction.ipynb](diabetes-prediction.ipynb).

This is a study of a public dataset, not a medical tool.

## Result

A logistic regression, chosen by cross-validation on 614 patients and tested on the other 154:

| On unseen patients | ROC AUC | Accuracy | Ill patients found | Alarms that are right |
|---|---|---|---|---|
| Usual threshold, 50% | 0.865 | 0.773 | 56% | 73% |
| **Screening threshold, 31%** | 0.865 | **0.779** | **78%** | 66% |
| Calling everybody healthy | 0.5 | 0.649 | 0% | |

The screening threshold is chosen on the training patients. Five kinds of models were compared; the
best ones differ by less than the spread of the cross-validation folds.

## How leaks are avoided

- The test patients are set aside before anything is learned.
- Medians and scaling are learned inside each cross-validation fold, by one scikit-learn pipeline.
- The diagnosis is never used to fill in missing values. Doing that makes a model look better than
  90% accurate on this dataset, because the filled values give the answer away.

## Run

Requires Python 3.12 or newer.

```sh
pip install -r requirements.txt
python download_data.py
python train.py
```

This compares the models, tunes the best one, prints the test scores and saves the model to
`diabetes.joblib`. Load only model files that you trust: joblib files can run code.

## Code

| File | Content |
|---|---|
| `download_data.py` | Downloads the dataset from OpenML |
| `diabetes/data.py` | Loading and splitting |
| `diabetes/features.py` | Zeros that mean "not measured" |
| `diabetes/models.py` | Pipelines, models and their search spaces |
| `diabetes/evaluation.py` | Comparison, tuning, threshold and test scores |
| `diabetes/charts.py` | Charts of the notebook |
| `train.py` | Command line program |

## Tests

The tests use invented patients, so the dataset is not needed.

```sh
pip install -r requirements-dev.txt
pytest
```

## License

[MIT](LICENSE)
