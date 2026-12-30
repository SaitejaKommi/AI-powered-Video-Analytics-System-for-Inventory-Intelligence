import hmac
import os
import time
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from src.pipeline import Pipeline
from src.utils.config import ConfigError, load_config
from src.utils.video import mask_credentials

st.set_page_config(page_title="Cement Godown", layout="wide", page_icon="📦")


@st.cache_resource
def get_pipeline():
    """One pipeline for the whole server. One per tab would count every bag twice."""
    p = Pipeline(load_config())
    p.run_schedule()
    return p


try:
    pipeline = get_pipeline()
except (ConfigError, OSError) as e:
    st.error(f"Problem in configs/config.yaml:\n\n{e}")
    st.stop()

cfg, db = pipeline.cfg, pipeline.db
OWNER_PIN = os.getenv("OWNER_PIN", "")


HOURS = cfg["alerts"]["business_hours"]
CAMERA_MODES = {"always": "Always on", "off": "Off"}
if HOURS:
    CAMERA_MODES = {"always": "Always on", "hours": f"Shop hours only ({HOURS[0]} to {HOURS[1]})", "off": "Off"}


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
    mode = st.radio(
        "Camera mode", list(CAMERA_MODES), format_func=CAMERA_MODES.get, index=list(CAMERA_MODES).index(pipeline.mode),
        disabled=not is_owner(), label_visibility="collapsed")
    if mode != pipeline.mode and is_owner():
        with st.spinner("Switching the camera..."):
            pipeline.set_mode(mode)
        st.rerun()
    st.caption("Always on is best. The model rests by itself when nothing moves, and it still watches at night.")
    st.caption(mask_credentials(cfg["video"]["source"]))

st.title("📦 Cement Godown")
if pipeline.target.lower() == "person":
    st.warning("Demo mode: the camera is counting **people**, not cement bags. Train a bag model first.")


def camera_status():
    if pipeline.error:
        st.error(f"Camera problem, trying again by itself: {pipeline.error}")
    elif not pipeline.running:
        st.error("Camera is off. Bags are not being counted.")
    elif not pipeline.connected:
        st.error("No video from the camera. Bags are not being counted.")
    else:
        st.success("Camera is on. Nothing is moving." if pipeline.resting else "Camera is on and counting.")


@st.fragment(run_every=2)
def today_view():
    camera_status()
    stock = db.get_stock()
    if not stock:
        st.info("Start by entering each brand under **Stock**.")
        return

    summary = {row["brand"]: row for row in db.get_day_summary()}
    unnamed_out, unnamed_in = db.get_unnamed()
    a, b, c, d = st.columns(4)
    a.metric("Bags in shop now", db.get_live_total())
    b.metric("Sold today", sum(r["sold"] for r in summary.values()))
    c.metric("Came today", sum(r["came"] for r in summary.values()))
    d.metric("Not named yet", unnamed_out + unnamed_in, help="Bags the camera saw moving with no bill. Name them under Live log.")
    if unnamed_out or unnamed_in:
        moved = [text for n, text in ((unnamed_out, f"{unnamed_out} went out"), (unnamed_in, f"{unnamed_in} came in")) if n]
        st.warning(f"Bags with no name: {' and '.join(moved)}. Open **Live log** and say whose they are.")

    low = db.get_low_stock()
    if low:
        st.error("**Order soon:** " + ", ".join(f"{brand} ({n} left)" for brand, n, _ in low))

    # Unnamed bags already have their own message above.
    unexplained = db.get_unexplained() - (unnamed_out - unnamed_in)
    if unexplained > 0:
        st.error(f"The camera saw {unexplained} more bags leave than the bills say. "
                 "Check the red bills in Live log, then count the stock.")
    elif unexplained < 0:
        st.warning(f"The camera saw {-unexplained} fewer bags leave than the bills say. "
                   "It may have missed some, or a delivery was not entered.")

    limits, low_names = db.get_low_limits(), {brand for brand, _, _ in low}
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Stock by brand")
        st.dataframe(pd.DataFrame(
            [(brand, n, summary[brand]["sold"], summary[brand]["came"],
              "🔴 Order" if brand in low_names else "✅ OK" if limits.get(brand) else "No limit set")
             for brand, n in stock.items()],
            columns=["Brand", "Bags", "Sold today", "Came today", "Level"]), hide_index=True, width="stretch")
    with right:
        st.subheader("Alerts")
        alerts = db.get_recent_alerts(8)
        if alerts:
            st.dataframe(pd.DataFrame([(when(t), detail) for t, _, _, detail in alerts], columns=["Time", "Alert"]),
                         hide_index=True, width="stretch")
        else:
            st.caption("No alerts.")


def clock(timestamp, seconds=False):
    return datetime.fromisoformat(timestamp).strftime("%I:%M:%S %p" if seconds else "%I:%M %p").lstrip("0")


def when(timestamp):
    return f"{datetime.fromisoformat(timestamp):%d %b}, {clock(timestamp)}"


def load_title(load):
    out, seen = load["direction"] == "OUT", len(load["times"]) - len(load["back"])
    who = load["party"] or {"UNNAMED": "Not named yet", "MISTAKE": "Camera mistake"}.get(load["status"], "No name")
    span = clock(load["start"])
    if clock(load["end"]) != span:
        span += f" to {clock(load['end'])}"
    note = ""
    if load["status"] == "OPEN":
        note = f"  |  loading, {seen} of {load['billed']}"
    elif load["status"] == "DONE":
        extra = seen - load["billed"]
        note = "  |  ✅ matches" if extra == 0 else f"  |  🔴 billed {load['billed']}, {abs(extra)} {'extra' if extra > 0 else 'short'}"
    return f"{'⬆️ OUT' if out else '⬇️ IN'}  **{seen} bags**  |  {span}  |  {who}{note}"


def name_form(load):
    """Outside the live log, so its refresh cannot disturb typing."""
    out, seen, stock = load["direction"] == "OUT", len(load["times"]), db.get_stock()
    st.subheader(f"{seen} bags {'went out' if out else 'came in'}, {clock(load['start'])} to {clock(load['end'])}")
    with st.form("name_load"):
        party = st.text_input("Customer" if out else "Supplier")
        st.caption(f"Bags of each brand on the bill. The camera saw {seen}.")
        lines = {brand: st.number_input(f"{brand} ({n} in stock)", min_value=0, step=1,
                                        value=seen if len(stock) == 1 else 0) for brand, n in stock.items()}
        if st.form_submit_button("Save", type="primary", width="stretch"):
            try:
                db.name_load(load["ids"], party, lines)
            except ValueError as e:
                st.error(str(e))
            else:
                del st.session_state.naming
                st.rerun()
    a, b = st.columns(2)
    if a.button("Back", width="stretch"):
        del st.session_state.naming
        st.rerun()
    if b.button("Camera mistake, no bags moved", width="stretch"):
        try:
            db.dismiss_load(load["ids"])
        except ValueError as e:
            st.error(str(e))
        else:
            del st.session_state.naming
            st.rerun()


@st.fragment(run_every=2)
def live_log(day):
    loads = db.get_loads(day, cfg["counting"]["order_gap_minutes"])
    if not loads:
        st.caption("No bags moved on this day.")
        return
    gap = timedelta(minutes=cfg["counting"]["order_gap_minutes"])
    for load in loads:
        key = f"{load['direction']}_{load['start']}_{load['status']}_{load['party']}"
        with st.expander(load_title(load), key=f"load_{key}"):
            brands = list(load["lines"])
            if brands:
                st.write("Brands on the bill: " + describe(load["lines"]))
            if load["status"] == "UNNAMED":
                if datetime.now() - datetime.fromisoformat(load["end"]) <= gap:
                    st.caption("Bags may still be coming. It is better to name this load when it is finished.")
                if st.button("Say who and which brand", key=f"name_{key}", disabled=not is_owner() or not db.get_stock(),
                             help=None if is_owner() else "Unlock with the owner PIN first"):
                    st.session_state.naming = load
                    st.rerun()
            brand = brands[0] if len(brands) == 1 else " / ".join(brands) or "Not known yet"
            moves = sorted([(t, "Out" if load["direction"] == "OUT" else "In") for t in load["times"]]
                           + [(t, "Came back" if load["direction"] == "OUT" else "Went back") for t in load["back"]])
            if moves:
                st.dataframe(pd.DataFrame(
                    [(i, clock(t, seconds=True), move, brand) for i, (t, move) in enumerate(moves, 1)],
                    columns=["Bag", "Time", "Move", "Brand"]), hide_index=True, width="stretch")
            else:
                st.caption("The camera saw no bags for this bill.")


def log_view():
    if load := st.session_state.get("naming"):
        if is_owner():
            name_form(load)
            return
        del st.session_state.naming
    day = st.date_input("Day", value=date.today(), max_value=date.today(), format="DD/MM/YYYY")
    st.caption(f"Bags are grouped into one order until there is a pause of {cfg['counting']['order_gap_minutes']} minutes. "
               "Tap an order to see every bag.")
    live_log(None if day == date.today() else str(day))  # None keeps following today past midnight


def day_view():
    day = st.date_input("Day", value=date.today(), max_value=date.today(), format="DD/MM/YYYY", key="total_day")
    rows = db.get_day_summary(str(day))
    if not rows:
        st.caption("Nothing saved for this day.")
        return
    st.metric(f"Total sale, {day:%d %b %Y}", f"{sum(r['sold'] for r in rows)} bags")
    table = pd.DataFrame([list(r.values()) for r in rows],
                         columns=["Brand", "Morning stock", "Came", "Sold", "Corrected", "Stock at end"])
    total = pd.DataFrame([["Total", *table.iloc[:, 1:].sum()]], columns=table.columns)
    table = pd.concat([table, total], ignore_index=True)
    st.dataframe(table, hide_index=True, width="stretch")
    unnamed = sum(db.get_unnamed())
    if unnamed:
        st.warning(f"{unnamed} bags are not named yet, so they are not in these numbers. Name them under **Live log**.")
    st.download_button("Download (CSV)", table.to_csv(index=False).encode("utf-8-sig"), f"sale-{day}.csv", "text/csv")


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
        st.info("Enter each brand under **Stock** first.")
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
        st.subheader("Correct one brand")
        if any(db.get_unnamed()):
            st.warning("Some bags are not named yet. Name them under **Live log** first, or they will be taken off twice.")
        brand = st.selectbox("Brand", list(stock))
        with st.form(f"edit_{brand}_{stock[brand]}"):
            bags = st.number_input(f"Correct number of bags (now {stock[brand]})", min_value=0, step=1, value=stock[brand])
            reason = st.selectbox("Reason", ["Wrong number was typed", "Counted again", "Damaged bags", "Other"])
            if st.form_submit_button("Save", type="primary", width="stretch"):
                try:
                    db.set_brand_stock(brand, bags, reason, expected=stock[brand])
                    st.session_state.count_result = f"{brand} is now {bags}."
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

        st.subheader("Low stock alert")
        st.caption("Alert when a brand falls to this many bags. 0 means no alert.")
        limits = db.get_low_limits()
        with st.form("limits"):
            new = {b: st.number_input(f"{b} ({n} in stock)", min_value=0, step=1, value=limits.get(b, 0), key=f"limit_{b}")
                   for b, n in stock.items()}
            if st.form_submit_button("Save limits", width="stretch"):
                db.set_low_limits(new)
                st.session_state.count_result = "Limits saved."
                st.rerun()

        st.subheader("Count the whole godown")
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
    camera_status()
    frame = pipeline.snapshot()
    if frame is None:
        st.caption("No picture yet.")
        return
    st.image(frame, width="stretch")
    if pipeline.running and not pipeline.resting:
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
    st.subheader("Stock corrected by hand")
    st.dataframe(pd.DataFrame([(when(t), brand, f"{change:+d}", note) for t, brand, change, note in db.get_corrections()],
                              columns=["Time", "Brand", "Change", "Why"]), hide_index=True, width="stretch")


VIEWS = {"Today": today_view, "Live log": log_view, "Loading": loading_view, "Daily total": day_view,
         "Stock": count_view, "Camera": camera_view, "Bills": history_view}
# Not st.tabs: that would run every view, and stream video, all the time.
choice = st.segmented_control("View", list(VIEWS), default="Today", required=True, label_visibility="collapsed")
VIEWS[choice]()
