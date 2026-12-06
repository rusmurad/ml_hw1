import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def load_artifact() -> dict:
    """Load the model artifact stored beside this module."""
    with Path(__file__).with_name("model.pickle").open("rb") as file:
        return pickle.load(file)


def preprocess(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Apply the training preprocessing and return model-ordered features."""
    result = df.loc[:, artifact["input_columns"]].copy()
    numeric_columns = ["mileage", "engine", "max_power"]
    result[numeric_columns] = result[numeric_columns].apply(
        lambda col: pd.to_numeric(
            col.astype("string").str.split().str[0], errors="coerce"
        ).astype(float)
    )
    result = result.fillna(artifact["medians"])
    result[["engine", "seats"]] = result[["engine", "seats"]].astype(int)

    for column in artifact["cat_columns"]:
        result[column] = pd.Categorical(
            result[column], categories=artifact["categories"][column]
        )

    result = pd.get_dummies(
        result,
        columns=artifact["cat_columns"],
        drop_first=True,
        dtype=int,
    )
    return result.loc[:, artifact["feature_names"]]


def predict(df: pd.DataFrame, artifact: dict) -> np.ndarray:
    """Predict prices with the provided artifact and input rows."""
    return artifact["model"].predict(preprocess(df, artifact))
