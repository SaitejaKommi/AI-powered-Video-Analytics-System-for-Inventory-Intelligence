import hmac
import os
import time
from datetime import date

import pandas as pd
import streamlit as st

from src.pipeline import Pipeline
from src.utils.config import ConfigError, load_config
from src.utils.video import mask_credentials

st.set_page_config(page_title="Cement Godown", layout="wide", page_icon="📦")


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
OWNER_PIN = os.getenv("OWNER_PIN", "")


def is_owner():
    return not OWNER_PIN or st.session_state.get("owner", False)


def describe(lines):
    return ", ".join(f"{brand} {n}" for brand, n in lines.items())


def result(slip):
    difference = slip["seen"] - slip["billed"]
    if slip["status"] == "OPEN":
        return "Loading"
    if slip["status"] == "CANCELLED":
        return "Cancelled"
    if difference == 0:
        return "✅ OK"
    return f"🔴 {abs(difference)} {'extra' if difference > 0 else 'short'}"


with st.sidebar:
    st.header("Owner")
    if not OWNER_PIN:
        st.warning("No OWNER_PIN in .env, so anyone here can change the stock.")
    elif is_owner():
        if st.button("Lock", width="stretch"):
            st.session_state.owner = False
            st.rerun()
    else:
        with st.form("pin", clear_on_submit=True):
            pin = st.text_input("PIN", type="password")
            if st.form_submit_button("Unlock", width="stretch"):
                time.sleep(1)  # slows down guessing
                if hmac.compare_digest(pin.encode(), OWNER_PIN.encode()):
                    st.session_state.owner = True
                    st.rerun()
                st.error("Wrong PIN")

    st.header("Camera")
    st.caption(mask_credentials(cfg["video"]["source"]))
    if st.button("▶️ Start", width="stretch"):
        pipeline.start()
    if st.button("⏹️ Stop", width="stretch", disabled=not is_owner()):
        pipeline.stop()

st.title("📦 Cement Godown")
if pipeline.target.lower() == "person":
    st.warning("Demo mode: the camera is counting **people**, not cement bags. Train a bag model first.")


@st.fragment(run_every=2)
def today_view():
    if pipeline.error:
        st.error(f"Camera stopped: {pipeline.error}")
    elif not pipeline.running:
        st.error("Camera is off. Bags are not being counted.")
    elif not pipeline.connected:
        st.error("No video from the camera. Bags are not being counted.")
    else:
        st.success("Camera is running.")

    stock = db.get_stock()
    if not stock:
        st.info("Start by entering each brand under **Stock count**.")
        return

    slips = db.get_slips(day=str(date.today()))
    done = [s for s in slips if s["status"] == "DONE"]
    unexplained = db.get_unexplained()
    a, b, c, d = st.columns(4)
    a.metric("Total bags", sum(stock.values()))
    b.metric("Sold today", sum(s["billed"] for s in done if s["kind"] == "SALE"))
    c.metric("Delivered today", sum(s["billed"] for s in done if s["kind"] == "DELIVERY"))
    d.metric("Unexplained", unexplained, help="Billed stock minus what the camera counted, since the last stock count.")
    if unexplained > 0:
        st.error(f"The camera counted {unexplained} fewer bags in the godown than the bills say. "
                 "Check the red bills below, then count the stock.")
    elif unexplained < 0:
        st.warning(f"The camera counted {-unexplained} more bags in the godown than the bills say. "
                   "A delivery may be missing, or the camera missed bags going out.")

    sold, delivered = {}, {}
    for s in done:
        totals = sold if s["kind"] == "SALE" else delivered
        for brand, n in s["lines"].items():
            totals[brand] = totals.get(brand, 0) + n
    left, right = st.columns([1, 1.6])
    with left:
        st.subheader("Stock by brand")
        st.dataframe(pd.DataFrame(
            [(brand, n, sold.get(brand, 0), delivered.get(brand, 0)) for brand, n in stock.items()],
            columns=["Brand", "In stock", "Sold today", "Came today"]), hide_index=True, width="stretch")
    with right:
        st.subheader("Bills today")
        if slips:
            st.dataframe(pd.DataFrame(
                [(s["opened_at"][11:16], "Sale" if s["kind"] == "SALE" else "Delivery", s["party"],
                  describe(s["lines"]), s["billed"], s["seen"], result(s)) for s in slips],
                columns=["Time", "Type", "Name", "Bags", "Billed", "Camera", "Result"]),
                hide_index=True, width="stretch")
        else:
            st.caption("No bills yet today.")

    st.subheader("Alerts")
    alerts = db.get_recent_alerts(8)
    if alerts:
        st.dataframe(pd.DataFrame([(t[5:16], detail) for t, _, _, detail in alerts], columns=["Time", "Alert"]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No alerts.")


@st.fragment(run_every=1)
def loading_progress():
    slip = db.get_open_slip()
    if slip is None:
        st.rerun()  # finished from another phone
    a, b = st.columns(2)
    a.metric("Billed", slip["billed"])
    b.metric("Camera", slip["seen"])
    if slip["seen"] > slip["billed"]:
        st.error(f"{slip['seen'] - slip['billed']} more than the bill!")


def loading_view():
    slip = db.get_open_slip()
    if slip:
        st.subheader(f"{'Sale to' if slip['kind'] == 'SALE' else 'Delivery from'} {slip['party']}")
        st.write(describe(slip["lines"]))
        loading_progress()
        a, b = st.columns(2)
        if a.button("Finish", type="primary", width="stretch"):
            db.finish_slip(slip["id"])
            st.rerun()
        if b.button("Cancel (owner)", width="stretch", disabled=not is_owner()):
            db.cancel_slip(slip["id"])
            st.rerun()
        return

    stock = db.get_stock()
    if not stock:
        st.info("Enter each brand under **Stock count** first.")
        return
    st.caption("Fill this in before any bag moves. The camera then checks the number.")
    with st.form("slip"):
        kind = st.radio("Type", ["SALE", "DELIVERY"], horizontal=True,
                        format_func={"SALE": "Sale (going out)", "DELIVERY": "Delivery (coming in)"}.get)
        party = st.text_input("Customer or supplier")
        lines = {brand: st.number_input(f"{brand} ({n} in stock)", min_value=0, step=1) for brand, n in stock.items()}
        if st.form_submit_button("Start loading", type="primary", width="stretch"):
            short = [b for b, n in lines.items() if kind == "SALE" and n > stock[b]]
            if short:
                st.error(f"Not enough stock: {', '.join(short)}")
            else:
                try:
                    db.open_slip(kind, party, lines)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))


def count_view():
    if not is_owner():
        st.info("Unlock with the owner PIN to count stock.")
        return
    if message := st.session_state.pop("count_result", None):
        st.info(message)
    stock = db.get_stock()
    if stock:
        st.subheader("Count the godown")
        st.caption("Count every brand and enter the real numbers. Differences from the bills are shown after saving.")
        with st.form("count", clear_on_submit=False):
            counted = {brand: st.number_input(brand, min_value=0, step=1, value=None, placeholder="Bags counted",
                                              key=f"count_{brand}_{st.session_state.get('count_no', 0)}")
                       for brand in stock}
            if st.form_submit_button("Save count", type="primary", width="stretch"):
                if None in counted.values():
                    st.error("Count every brand before saving.")
                else:
                    try:
                        differences = db.set_counted_stock(counted)
                    except ValueError as e:
                        st.error(str(e))
                    else:
                        st.session_state.count_no = st.session_state.get("count_no", 0) + 1
                        st.session_state.count_result = "Saved. " + (
                            "Compared with the bills: " + ", ".join(f"{b} {n:+d}" for b, n in differences.items())
                            if differences else "Everything matches the bills.")
                        st.rerun()

    st.subheader("Add a brand")
    st.caption("For bags already in the godown. New stock from a supplier goes under **Loading** as a delivery.")
    with st.form("brand", clear_on_submit=True):
        name = st.text_input("Brand name", placeholder="UltraTech")
        bags = st.number_input("Bags in godown now", min_value=0, step=1)
        if st.form_submit_button("Add", width="stretch"):
            try:
                db.add_brand(name, bags)
                st.rerun()
            except ValueError as e:
                st.error(str(e))


@st.fragment(run_every=0.5)
def camera_view():
    frame = pipeline.snapshot()
    if frame is None:
        st.caption("No picture yet.")
        return
    st.image(frame, width="stretch")
    if pipeline.running:
        st.caption(f"{pipeline.fps:.1f} frames/s processed")
        if pipeline.connected and 0.5 < pipeline.fps < 8:
            st.warning("Below 8 frames/s, fast crossings can be missed. Use the sub stream "
                       "(DVR_SUBTYPE=1) or a smaller model.img_size.")


def history_view():
    slips = [(s["id"], s["opened_at"], s["kind"], s["party"], describe(s["lines"]),
              s["billed"], s["seen"], result(s)) for s in db.get_slips(limit=500)]
    table = pd.DataFrame(slips, columns=["Bill", "Time", "Type", "Name", "Bags", "Billed", "Camera", "Result"])
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "bills.csv", "text/csv")


VIEWS = {"Today": today_view, "Loading": loading_view, "Stock count": count_view,
         "Camera": camera_view, "History": history_view}
# Not st.tabs: that would run every view, and stream video, all the time.
choice = st.segmented_control("View", list(VIEWS), default="Today", required=True, label_visibility="collapsed")
VIEWS[choice]()
