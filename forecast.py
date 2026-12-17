from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = ["temperature", "pluie", "animation", "jour"]
DAY_ORDER = [
    "lundi",
    "mardi",
    "mercredi",
    "jeudi",
    "vendredi",
    "samedi",
    "dimanche",
]


def load_data(history_path: Path, forecast_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = pd.read_csv(history_path)
    future = pd.read_csv(forecast_path)
    history["date"] = pd.to_datetime(history["date"])
    future["date"] = pd.to_datetime(future["date"])
    return history, future


def train_forecast_model(history: pd.DataFrame):
    preprocessor = ColumnTransformer(
        [
            ("jour", OneHotEncoder(handle_unknown="ignore"), ["jour"]),
            ("numerique", "passthrough", ["temperature", "pluie", "animation"]),
        ]
    )
    model = make_pipeline(
        preprocessor,
        ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    )
    model.fit(history[FEATURE_COLUMNS], history["chocolats_vendus"])
    return model


def make_forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    model = train_forecast_model(history)
    forecast = future.copy()
    forecast["prevision"] = model.predict(future[FEATURE_COLUMNS]).round().astype(int)
    forecast["fort"] = forecast["prevision"] > forecast["prevision"].mean()
    return forecast


def weekday_averages(history: pd.DataFrame) -> pd.DataFrame:
    averages = (
        history.groupby("jour", as_index=False)["chocolats_vendus"]
        .mean()
        .rename(columns={"chocolats_vendus": "moyenne"})
    )
    averages["moyenne"] = averages["moyenne"].round().astype(int)
    averages["jour"] = pd.Categorical(
        averages["jour"], categories=DAY_ORDER, ordered=True
    )
    return averages.sort_values("jour").reset_index(drop=True)


def make_stock_plan(forecast: pd.DataFrame, safety_margin: float) -> pd.DataFrame:
    plan = forecast.copy()
    margin = max(0.0, safety_margin)
    plan["marge_securite"] = (
        plan["prevision"] * margin
    ).round().astype(int)
    plan["stock_recommande"] = (
        plan["prevision"] + plan["marge_securite"]
    ).astype(int)
    plan["marge_percent"] = int(round(margin * 100))
    return plan
