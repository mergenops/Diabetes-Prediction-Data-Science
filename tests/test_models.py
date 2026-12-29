import pandas as pd
import pytest
from sklearn.base import clone

from diabetes.data import split_patients
from diabetes.evaluation import (
    compare_models,
    decision_scores,
    majority_accuracy,
    score_on_test,
    threshold_for_recall,
    tune_model,
)
from diabetes.features import mark_missing
from diabetes.models import MODELS, SEARCH_SPACES, build_pipeline


def test_every_model_has_a_valid_search_space() -> None:
    assert MODELS.keys() == SEARCH_SPACES.keys()
    for name, space in SEARCH_SPACES.items():
        assert space.keys() <= MODELS[name].get_params().keys()


@pytest.mark.parametrize("name", MODELS)
def test_models_accept_patients_without_measurements(name: str, patients: pd.DataFrame) -> None:
    x_train, x_test, y_train, _ = split_patients(patients)
    unmeasured = x_test.assign(Glucose=0, BloodPressure=0, SkinThickness=0, Insulin=0, BMI=0)
    model = build_pipeline(clone(MODELS[name])).fit(x_train, y_train)
    assert set(model.predict(unmeasured)) <= {0, 1}
    assert decision_scores(model, unmeasured).notna().all()


def test_medians_come_from_the_training_rows_only(patients: pd.DataFrame) -> None:
    x_train, x_test, y_train, _ = split_patients(patients)
    model = build_pipeline(clone(MODELS["Logistic regression"])).fit(x_train, y_train)
    model.predict(x_test.assign(Insulin=999))
    expected = mark_missing(x_train).median()
    assert model.named_steps["impute"].statistics_ == pytest.approx(expected.to_numpy())


def test_compare_tune_and_score(patients: pd.DataFrame) -> None:
    x_train, x_test, y_train, y_test = split_patients(patients)
    results = compare_models(x_train, y_train, repeats=1)
    assert results["roc_auc"].is_monotonic_decreasing
    assert set(results.index) == set(MODELS)

    search = tune_model("Logistic regression", x_train, y_train, iterations=3)
    scores = score_on_test(search.best_estimator_, x_test, y_test)
    assert scores["roc_auc"] > 0.8
    assert 0.5 <= majority_accuracy(y_test) < 1


def test_lower_threshold_finds_more_ill_patients(patients: pd.DataFrame) -> None:
    x_train, x_test, y_train, y_test = split_patients(patients)
    model = build_pipeline(clone(MODELS["Logistic regression"])).fit(x_train, y_train)
    threshold = threshold_for_recall(model, x_train, y_train, recall=0.95)
    usual = score_on_test(model, x_test, y_test)
    careful = score_on_test(model, x_test, y_test, threshold)
    assert threshold < 0.5
    assert careful["recall"] >= usual["recall"]
    assert careful["roc_auc"] == usual["roc_auc"]
