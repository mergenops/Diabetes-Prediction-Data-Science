"""Cleaning that needs a single patient row only, so it cannot leak information.

Everything that is learned from the data, such as medians, belongs to the pipeline in models.py.
"""

import numpy as np
import pandas as pd

# The dataset writes 0 for measurements that were not taken. A living patient cannot have these.
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def mark_missing(patients: pd.DataFrame) -> pd.DataFrame:
    return patients.assign(
        **{name: patients[name].replace(0, np.nan) for name in ZERO_MEANS_MISSING}
    )
