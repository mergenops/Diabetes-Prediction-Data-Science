"""Model pipelines. Every step is fitted inside the cross-validation folds."""

from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from diabetes.data import SEED
from diabetes.features import mark_missing

MODEL_STEP = "model"

MODELS: dict[str, ClassifierMixin] = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Nearest neighbors": KNeighborsClassifier(n_neighbors=15),
    "Support vector machine": SVC(),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, random_state=SEED
    ),
    "Gradient boosting": GradientBoostingClassifier(random_state=SEED),
}

SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "Logistic regression": {"alpha": [0.1, 0.3, 1, 3, 10, 30, 100]},
    "Nearest neighbors": {
        "n_neighbors": [9, 15, 21, 31, 45],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "Support vector machine": {
        "C": [0.1, 0.3, 1, 3, 10, 30],
        "gamma": ["scale", 0.003, 0.01, 0.03, 0.1],
    },
    "Random forest": {
        "max_depth": [4, 6, 8, None],
        "min_samples_leaf": [1, 3, 5, 10, 20],
        "max_features": ["sqrt", 0.5, None],
    },
    "Gradient boosting": {
        "learning_rate": [0.02, 0.05, 0.1],
        "n_estimators": [50, 100, 200],
        "max_depth": [1, 2, 3],
        "subsample": [0.7, 1.0],
        "min_samples_leaf": [1, 10, 20],
    },
}


def build_pipeline(model: ClassifierMixin) -> Pipeline:
    """Raw patient rows in, prediction out."""
    return Pipeline(
        [
            ("missing", FunctionTransformer(mark_missing)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (MODEL_STEP, model),
        ]
    )
