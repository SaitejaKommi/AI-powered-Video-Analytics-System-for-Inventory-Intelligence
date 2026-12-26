import pandas as pd
import streamlit as st

from src.pipeline import Pipeline
from src.utils.config import ConfigError, load_config
from src.utils.video import mask_credentials

st.set_page_config(page_title="Shop Inventory", layout="wide", page_icon="📦")


@st.cache_resource
def get_pipeline():
    """One pipeline for the whole server. One per tab would count every bag twice."""
    return Pipeline(load_config())


try:
    pipeline = get_pipeline()
except (ConfigError, OSError) as e:
    st.error(f"Problem in configs/config.yaml:\n\n{e}")
    st.stop()

cfg, db = pipeline.cfg, pipeline.db
target = pipeline.target

st.title("📦 Shop Inventory")
if target.lower() == "person":
    st.warning("Demo mode: this is counting **people**, not cement bags. "
               "Train a bag model, then update `model.path` and `counting.target_class`.")

with st.sidebar:
    st.header("Camera")
    st.text(mask_credentials(cfg["video"]["source"]))
    if st.button("▶️ Start", width="stretch"):
        pipeline.start()
    if st.button("⏹️ Stop", width="stretch"):
        pipeline.stop()
    st.caption("Counting continues if you close this tab.")

    st.header("Set stock")
    st.caption("Enter the opening stock once, then correct it after each physical count.")
    with st.form("set_stock"):
        actual = st.number_input("Actual bags in storage", min_value=0, step=1,
                                 value=max(0, db.get_current_count()))
        if st.form_submit_button("Save", width="stretch"):
            db.set_stock(actual)
            st.toast(f"Stock set to {actual}")

    st.header("Export")
    st.download_button(
        "Download ledger (CSV)", width="stretch", file_name="stock_ledger.csv", mime="text/csv",
        data=lambda: pd.DataFrame(
            db.get_recent_events(-1), columns=["Time", "Type", "Track ID", "Stock"]
        ).to_csv(index=False))

video_col, info_col = st.columns([2.5, 1])


@st.fragment(run_every=0.5)
def live_view():
    if pipeline.error:
        st.error(f"Stopped: {pipeline.error}")
    elif not pipeline.running:
        st.info("Camera is off. Press Start in the sidebar.")
    elif not pipeline.connected:
        st.warning("Connecting to the camera…")

    frame = pipeline.snapshot()
    if frame is not None:
        st.image(frame, width="stretch")
        if pipeline.running:
            st.caption(f"{pipeline.fps:.1f} frames/s processed")
            if pipeline.connected and 0.5 < pipeline.fps < 8:
                st.warning("Below 8 frames/s, fast crossings can be missed. Use the sub stream "
                           "(DVR_SUBTYPE=1) or a smaller model.img_size.")


@st.fragment(run_every=1)
def live_info():
    stock = db.get_current_count()
    came_in, went_out = db.get_day_totals()
    st.metric("Current stock", stock)
    a, b = st.columns(2)
    a.metric("In today", came_in)
    b.metric("Out today", went_out)
    if stock < 0:
        st.error("Stock is below zero: the opening stock is wrong or some INs were missed.")
    elif not db.has_events():
        st.info("Set the opening stock in the sidebar first.")

    st.subheader("Movements")
    events = db.get_recent_events(8)
    if events:
        st.dataframe(pd.DataFrame(
            [(time[5:16], kind, stock) for time, kind, _, stock in events],
            columns=["Time", "Type", "Stock"]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No movements yet.")

    st.subheader("Alerts")
    alerts = db.get_recent_alerts(5)
    if alerts:
        st.dataframe(pd.DataFrame(
            [(time[5:16], detail) for time, _, _, detail in alerts], columns=["Time", "Alert"]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No alerts.")


with video_col:
    live_view()
with info_col:
    live_info()
