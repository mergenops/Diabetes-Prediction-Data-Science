import numpy as np
import pandas as pd
import pytest

PATIENTS = 240


@pytest.fixture(scope="session")
def patients() -> pd.DataFrame:
    """Invented patients with the columns of the real file. High glucose raises the risk."""
    rng = np.random.default_rng(0)
    glucose = rng.normal(120, 30, PATIENTS).clip(50, 200).round()
    outcome = (glucose + rng.normal(0, 20, PATIENTS) > 135).astype(int)
    insulin = rng.normal(150, 60, PATIENTS).clip(20, 600).round()
    insulin[::3] = 0
    glucose[5] = 0
    return pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 10, PATIENTS),
            "Glucose": glucose,
            "BloodPressure": rng.normal(70, 10, PATIENTS).round(),
            "SkinThickness": rng.normal(28, 8, PATIENTS).clip(7, 60).round(),
            "Insulin": insulin,
            "BMI": rng.normal(32, 6, PATIENTS).clip(18, 60).round(1),
            "DiabetesPedigreeFunction": rng.exponential(0.4, PATIENTS).round(3),
            "Age": rng.integers(21, 80, PATIENTS),
            "Outcome": outcome,
        }
    )
