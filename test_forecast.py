from pathlib import Path

import pandas as pd

from forecast import load_data, make_forecast, weekday_averages


ROOT = Path(__file__).resolve().parent


def test_load_and_forecast_shapes():
    history, future = load_data(
        ROOT / "defi5_chocolats_ventes.csv",
        ROOT / "defi5_a_prevoir.csv",
    )
    forecast = make_forecast(history, future)

    assert len(history) == 94
    assert len(forecast) == 8
    assert (forecast["prevision"] >= 0).all()
    assert {"jour", "prevision", "fort"} <= set(forecast.columns)


def test_forecast_has_strong_days():
    history, future = load_data(
        ROOT / "defi5_chocolats_ventes.csv",
        ROOT / "defi5_a_prevoir.csv",
    )
    forecast = make_forecast(history, future)

    assert forecast["fort"].any()
    assert forecast.loc[forecast["fort"], "prevision"].min() > forecast[
        "prevision"
    ].mean()


def test_weekday_average_order_and_values():
    history, _ = load_data(
        ROOT / "defi5_chocolats_ventes.csv",
        ROOT / "defi5_a_prevoir.csv",
    )
    averages = weekday_averages(history)

    assert averages["jour"].tolist() == [
        "lundi",
        "mardi",
        "mercredi",
        "jeudi",
        "vendredi",
        "samedi",
        "dimanche",
    ]
    assert (averages["moyenne"] >= 0).all()
