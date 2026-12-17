from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecast import load_data, make_forecast, make_stock_plan, weekday_averages


ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "defi5_chocolats_ventes.csv"
FORECAST_PATH = ROOT / "defi5_a_prevoir.csv"

st.set_page_config(
    page_title="Zéro Tasses Perdus",
    page_icon="☕",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #fbfaf7; }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #ebe7df;
        border-radius: 14px;
        padding: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_results():
    history, future = load_data(HISTORY_PATH, FORECAST_PATH)
    forecast = make_forecast(history, future)
    averages = weekday_averages(history)
    return history, forecast, averages


history, forecast, averages = get_results()

st.title("☕ Zéro Tasses Perdus")
st.caption("Prévisions du 17 au 24 décembre 2026")
st.caption("Recherche vectorielle locale des journées similaires : ChromaDB")

safety_margin_percent = st.slider(
    "Marge de sécurité pour les stocks",
    min_value=0,
    max_value=30,
    value=10,
    step=5,
    format="%d%%",
)
stock_plan = make_stock_plan(
    forecast,
    safety_margin=safety_margin_percent / 100,
)

total_forecast = int(forecast["prevision"].sum())
strongest = forecast.loc[forecast["prevision"].idxmax()]
average_forecast = int(forecast["prevision"].mean())

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Prévision sur 8 jours", f"{total_forecast:,}".replace(",", " ") + " tasses")
metric2.metric("Moyenne par jour", f"{average_forecast} tasses")
metric3.metric(
    "Jour le plus fort",
    f"{strongest['jour'].capitalize()}",
    f"{int(strongest['prevision'])} tasses",
)

st.subheader("Courbe des ventes")

recent_history = history.tail(21)
curve = go.Figure()
curve.add_trace(
    go.Scatter(
        x=recent_history["date"],
        y=recent_history["chocolats_vendus"],
        mode="lines+markers",
        name="Ventes observées",
        line=dict(color="#9a8f80", width=2),
        marker=dict(size=7),
    )
)

normal = forecast.loc[~forecast["fort"]]
strong = forecast.loc[forecast["fort"]]
curve.add_trace(
    go.Scatter(
        x=normal["date"],
        y=normal["prevision"],
        mode="lines+markers",
        name="Prévision",
        line=dict(color="#6a8caf", width=3, dash="dash"),
        marker=dict(size=9, color="#6a8caf"),
    )
)
curve.add_trace(
    go.Scatter(
        x=strong["date"],
        y=strong["prevision"],
        mode="markers",
        name="Jour fort",
        marker=dict(
            size=17,
            color="#e0a12f",
            line=dict(color="#fff", width=2),
        ),
        hovertemplate="%{x|%A %d %B}<br><b>%{y} tasses</b><extra></extra>",
    )
)
curve.update_layout(
    height=420,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis_title=None,
    yaxis_title="Chocolats vendus",
    plot_bgcolor="white",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=40, b=20),
)
curve.update_xaxes(showgrid=False)
curve.update_yaxes(gridcolor="#eeeae3", rangemode="tozero")
st.plotly_chart(curve, use_container_width=True)

left, right = st.columns([1.15, 1])

with left:
    st.subheader("Prévisions détaillées")
    display_forecast = forecast.copy()
    display_forecast["date"] = display_forecast["date"].dt.strftime("%d/%m")
    display_forecast["Niveau"] = display_forecast["fort"].map(
        {True: "Jour fort", False: "Normal"}
    )
    display_forecast = display_forecast.rename(
        columns={
            "date": "Date",
            "jour": "Jour",
            "temperature": "Temp.",
            "pluie": "Pluie",
            "animation": "Animation",
            "prevision": "Prévision",
        }
    )
    st.dataframe(
        display_forecast[
            ["Date", "Jour", "Prévision", "Niveau", "Temp.", "Pluie", "Animation"]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Plan de stock journalier")
    display_stock = stock_plan.copy()
    display_stock["date"] = display_stock["date"].dt.strftime("%d/%m")
    display_stock = display_stock.rename(
        columns={
            "date": "Date",
            "jour": "Jour",
            "prevision": "Ventes prévues",
            "marge_securite": "Marge de sécurité",
            "stock_recommande": "Stock recommandé",
        }
    )
    st.dataframe(
        display_stock[
            ["Date", "Jour", "Ventes prévues", "Marge de sécurité", "Stock recommandé"]
        ],
        hide_index=True,
        use_container_width=True,
    )

with right:
    st.subheader("Moyenne historique par jour")
    average_chart = go.Figure()
    overall_average = int(history["chocolats_vendus"].mean())
    colors = [
        "#e0a12f"
        if value >= overall_average
        else "#8fa8bd"
        for value in averages["moyenne"]
    ]
    average_chart.add_trace(
        go.Bar(
            x=averages["jour"].str.capitalize(),
            y=averages["moyenne"],
            marker_color=colors,
            text=averages["moyenne"],
            textposition="outside",
        )
    )
    average_chart.add_hline(
        y=overall_average,
        line_dash="dot",
        line_color="#a49a8d",
        annotation_text=f"Moyenne générale : {overall_average}",
        annotation_position="bottom right",
    )
    average_chart.update_layout(
        height=350,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis=dict(title="Tasses", gridcolor="#eeeae3", rangemode="tozero"),
    )
    st.plotly_chart(average_chart, use_container_width=True)

st.download_button(
    "Télécharger les prévisions CSV",
    forecast.to_csv(index=False).encode("utf-8"),
    file_name="previsions_17_24_decembre.csv",
    mime="text/csv",
)

st.download_button(
    "Télécharger le plan de stock CSV",
    stock_plan.to_csv(index=False).encode("utf-8"),
    file_name="plan_stock_17_24_decembre.csv",
    mime="text/csv",
)
