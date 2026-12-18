"""Streamlit dashboard over the predictions database."""
import pandas as pd
import streamlit as st

from pdm import config, store

st.set_page_config(page_title="Predictive Maintenance", layout="wide")
st.title("Predictive Maintenance")


def read(sql, *params) -> pd.DataFrame:
    db = store.connect()
    try:
        return pd.read_sql_query(sql, db, params=params)
    finally:
        db.close()


@st.fragment(run_every=2)
def live():
    fleet = read("""SELECT engine_id, cycle, predicted_rul, status, received_at FROM predictions p
                    WHERE cycle = (SELECT MAX(cycle) FROM predictions WHERE engine_id = p.engine_id)
                    ORDER BY predicted_rul""")
    if fleet.empty:
        st.info(f"Waiting for data. Predictions start after {config.WINDOW} cycles per engine.")
        return
    fleet["last_update"] = pd.to_datetime(fleet.pop("received_at"), unit="s", utc=True)

    counts = fleet["status"].value_counts()
    for column, name in zip(st.columns(3), ("CRITICAL", "WARNING", "NORMAL")):
        column.metric(name.title(), int(counts.get(name, 0)))
    st.subheader("Fleet (most urgent first)")
    st.dataframe(fleet, hide_index=True)

    engine = st.selectbox("Engine", sorted(fleet["engine_id"]), key="engine")
    history = read("""SELECT cycle, predicted_rul, true_rul FROM predictions
                      WHERE engine_id = ? ORDER BY cycle""", engine)
    st.subheader("Remaining useful life (cycles)")
    columns = ["predicted_rul"] + (["true_rul"] if history["true_rul"].notna().any() else [])
    st.line_chart(history, x="cycle", y=columns)
    st.caption(f"Critical at or below {config.CRITICAL_RUL}, warning at or below "
               f"{config.WARNING_RUL}. Predictions are capped at {config.RUL_CAP}.")


live()
