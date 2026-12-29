"""Model comparison, tuning and the final test."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from diabetes.data import SEED
from diabetes.models import MODEL_STEP, MODELS, SEARCH_SPACES, build_pipeline

FOLDS = 5
REPEATS = 3
SEARCH_ITERATIONS = 25
PARALLEL_JOBS = 4
# Two thirds of the patients are healthy, so accuracy alone would reward missing the ill ones.
MAIN_METRIC = "roc_auc"
METRICS = [MAIN_METRIC, "accuracy", "recall"]


def compare_models(
    features: pd.DataFrame, target: pd.Series, repeats: int = REPEATS
) -> pd.DataFrame:
    """Cross-validate every model on the training patients, best first."""
    folds = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=repeats, random_state=SEED)
    rows = {}
    for name, model in MODELS.items():
        scores = cross_validate(
            build_pipeline(clone(model)),
            features,
            target,
            cv=folds,
            scoring=METRICS,
            n_jobs=PARALLEL_JOBS,
        )
        row = {metric: scores[f"test_{metric}"].mean() for metric in METRICS}
        rows[name] = {**row, "roc_auc_std": scores[f"test_{MAIN_METRIC}"].std()}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values(MAIN_METRIC, ascending=False)


def tune_model(
    name: str, features: pd.DataFrame, target: pd.Series, iterations: int = SEARCH_ITERATIONS
) -> RandomizedSearchCV:
    """Search better settings for one model, again on the training patients only."""
    space = {f"{MODEL_STEP}__{key}": values for key, values in SEARCH_SPACES[name].items()}
    combinations = 1
    for values in space.values():
        combinations *= len(values)
    search = RandomizedSearchCV(
        build_pipeline(clone(MODELS[name])),
        space,
        n_iter=min(iterations, combinations),
        scoring=MAIN_METRIC,
        cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=PARALLEL_JOBS,
    )
    return search.fit(features, target)


def decision_scores(model: Pipeline, features: pd.DataFrame) -> pd.Series:
    """Higher means more likely to have diabetes. Some models have no probabilities."""
    if hasattr(model, "predict_proba"):
        return pd.Series(model.predict_proba(features)[:, 1], index=features.index)
    return pd.Series(model.decision_function(features), index=features.index)


def threshold_for_recall(
    model: Pipeline, features: pd.DataFrame, target: pd.Series, recall: float
) -> float:
    """Probability from which to call a patient ill, so that ``recall`` of the ill are found.

    It is chosen on out-of-fold predictions of the training patients. The model needs probabilities.
    """
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    probabilities = cross_val_predict(
        clone(model), features, target, cv=folds, method="predict_proba"
    )[:, 1]
    return float(np.quantile(probabilities[target == 1], 1 - recall))


def score_on_test(
    model: Pipeline, features: pd.DataFrame, target: pd.Series, threshold: float | None = None
) -> dict[str, float]:
    """Use at the very end only: these patients must not influence any choice."""
    scores = decision_scores(model, features)
    predicted = model.predict(features) if threshold is None else (scores >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted),
        "recall": recall_score(target, predicted),
        "f1": f1_score(target, predicted),
        "roc_auc": roc_auc_score(target, scores),
    }


def majority_accuracy(target: pd.Series) -> float:
    """Accuracy of telling everyone the more common answer. A model must beat it."""
    return target.value_counts(normalize=True).max()
