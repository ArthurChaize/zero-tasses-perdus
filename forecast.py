from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import HashingVectorizer

import chromadb


FEATURE_COLUMNS = ["temperature", "pluie", "animation", "jour"]
VECTOR_FEATURES = [
    "temperature",
    "pluie",
    "animation",
    "jour",
    "ventes_voisines",
]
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
            (
                "numerique",
                "passthrough",
                ["temperature", "pluie", "animation", "ventes_voisines"],
            ),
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
    model.fit(history[VECTOR_FEATURES], history["chocolats_vendus"])
    return model


def row_description(row: pd.Series) -> str:
    rain = "avec pluie" if int(row["pluie"]) else "sans pluie"
    animation = "avec animation" if int(row["animation"]) else "sans animation"
    return (
        f"{row['jour']} temperature {row['temperature']} degres "
        f"{rain} {animation}"
    )


def add_vector_context(
    target: pd.DataFrame,
    history: pd.DataFrame,
    exclude_self: bool,
) -> pd.DataFrame:
    vectorizer = HashingVectorizer(
        n_features=128,
        alternate_sign=False,
        norm="l2",
    )
    client = chromadb.PersistentClient(path=".chroma")
    collection = client.get_or_create_collection(
        name="ventes_historiques",
        metadata={"description": "Journées de vente similaires"},
    )

    history_ids = [f"vente-{index}" for index in history.index]
    history_embeddings = vectorizer.transform(
        [row_description(row) for _, row in history.iterrows()]
    ).toarray()
    collection.upsert(
        ids=history_ids,
        embeddings=history_embeddings.tolist(),
        documents=[row_description(row) for _, row in history.iterrows()],
        metadatas=[
            {"ventes": int(row["chocolats_vendus"])}
            for _, row in history.iterrows()
        ],
    )

    target_embeddings = vectorizer.transform(
        [row_description(row) for _, row in target.iterrows()]
    ).toarray()
    neighbors = collection.query(
        query_embeddings=target_embeddings.tolist(),
        n_results=6,
        include=["metadatas", "documents"],
    )

    contextual = target.copy()
    neighbor_averages = []
    for row_index, found_ids in enumerate(neighbors["ids"]):
        found_metadatas = neighbors["metadatas"][row_index]
        found_sales = [
            int(metadata["ventes"])
            for neighbor_id, metadata in zip(found_ids, found_metadatas)
            if not (
                exclude_self
                and neighbor_id == f"vente-{contextual.index[row_index]}"
            )
        ]
        selected = found_sales[:5]
        neighbor_averages.append(
            sum(selected) / len(selected) if selected else 0.0
        )

    contextual["ventes_voisines"] = neighbor_averages
    return contextual


def make_forecast(history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    history_with_vectors = add_vector_context(history, history, exclude_self=True)
    forecast = future.copy()
    forecast_with_vectors = add_vector_context(future, history, exclude_self=False)

    model = train_forecast_model(history_with_vectors)
    forecast["prevision"] = (
        model.predict(forecast_with_vectors[VECTOR_FEATURES])
        .round()
        .astype(int)
    )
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
