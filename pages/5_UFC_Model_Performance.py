from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="UFC Edge | Model Performance", page_icon="📊", layout="wide")

DATA = Path(__file__).resolve().parents[1] / "data"
HISTORY = DATA / "ufc_prediction_history.csv"

st.markdown("""
<style>
.stApp { background:#090d12; color:#edf1f5; }
.block-container { max-width:1400px; padding-top:1.4rem; }
.mp-hero { padding:24px 28px; border:1px solid #303b48; border-radius:16px; background:linear-gradient(110deg,#1a2531,#10161e 70%); margin-bottom:20px; }
.mp-kicker { color:#f07845; font-size:.72rem; letter-spacing:.16em; font-weight:800; text-transform:uppercase; }
.mp-title { color:#fff; font-size:2.35rem; font-weight:850; letter-spacing:-.05em; margin:.25rem 0; }
.mp-sub { color:#aab5c1; }
[data-testid="stMetric"] { background:#151d26; border:1px solid #2b3541; border-radius:10px; padding:12px 15px; }
</style>
<div class="mp-hero">
 <div class="mp-kicker">UFC Edge · Model transparency</div>
 <div class="mp-title">MODEL PERFORMANCE</div>
 <div class="mp-sub">Track what the models predicted, what happened, and whether priced selections would have made a profit.</div>
</div>
""", unsafe_allow_html=True)

if not HISTORY.exists():
    st.info("The live tracker has not created a prediction history file yet. Predictions are recorded before fight night and settled when official results are available.")
    st.caption("Historical model validation is available on the UFC Dashboard after the model has trained.")
    st.stop()

try:
    history = pd.read_csv(HISTORY)
except Exception as exc:
    st.error(f"Could not read the UFC prediction tracker: {exc}")
    st.stop()

if history.empty:
    st.info("The prediction history is currently empty.")
    st.stop()

def graded(column):
    if column not in history.columns:
        return history.iloc[0:0]
    return history[history[column].isin(["Correct", "Incorrect"])].copy()

def market_summary(label, status_col, odds_col=None, profit_col=None):
    sample = graded(status_col)
    if sample.empty:
        return {"Market": label, "Record": "Not graded", "Accuracy": "—", "1u P/L": "—", "Yield": "—", "Graded": 0}
    wins = int((sample[status_col] == "Correct").sum())
    profit = None
    staked = 0
    if profit_col and profit_col in sample.columns:
        valid = pd.to_numeric(sample[profit_col], errors="coerce").dropna()
        if len(valid):
            profit, staked = float(valid.sum()), len(valid)
    elif odds_col and odds_col in sample.columns:
        odds = pd.to_numeric(sample[odds_col], errors="coerce")
        valid = sample[odds.notna()].copy()
        if len(valid):
            valid_odds = pd.to_numeric(valid[odds_col], errors="coerce")
            profit = float((valid_odds - 1).where(valid[status_col].eq("Correct"), -1).sum())
            staked = len(valid)
    return {
        "Market": label,
        "Record": f"{wins}-{len(sample)-wins}",
        "Accuracy": f"{wins/len(sample)*100:.1f}%",
        "1u P/L": f"{profit:+.2f}u" if profit is not None else "No saved prices",
        "Yield": f"{profit/staked*100:+.1f}%" if profit is not None and staked else "—",
        "Graded": len(sample),
    }

winner = graded("status")
wins = int((winner["status"] == "Correct").sum()) if len(winner) else 0
pending = int(history.get("status", pd.Series(dtype=str)).eq("Pending").sum())
void = int(history.get("status", pd.Series(dtype=str)).eq("Void").sum())
priced = winner[pd.to_numeric(winner.get("predicted_odds"), errors="coerce").notna()].copy() if "predicted_odds" in winner.columns else winner.iloc[0:0]
if len(priced):
    odds = pd.to_numeric(priced["predicted_odds"], errors="coerce")
    units = (odds - 1).where(priced["status"].eq("Correct"), -1)
    profit = float(units.sum())
    yield_pct = profit / len(priced) * 100
else:
    profit, yield_pct = None, None

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Winner accuracy", f"{wins/len(winner)*100:.1f}%" if len(winner) else "Not rated")
c2.metric("Correct picks", f"{wins}/{len(winner)}")
c3.metric("1u flat-stake P/L", f"{profit:+.2f}u" if profit is not None else "No odds")
c4.metric("Yield", f"{yield_pct:+.1f}%" if yield_pct is not None else "Not rated")
c5.metric("Pending / void", f"{pending} / {void}")

st.divider()
st.subheader("Performance by prediction market")
rows = [
    market_summary("Fight winner", "status", odds_col="predicted_odds"),
    market_summary("Method of victory", "method_status", profit_col="method_profit"),
    market_summary("Over 1.5 rounds", "over_1_5_status", profit_col="over_1_5_profit"),
    market_summary("Over 2.5 rounds", "over_2_5_status", profit_col="over_2_5_profit"),
]
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
st.caption("Profit and yield are only calculated where the tracker has a saved price or a recorded market profit. Unpriced picks are excluded, not assigned assumed odds.")

st.divider()
st.subheader("Event-by-event results")
if {"event_name", "event_date"}.issubset(history.columns):
    events = history.copy()
    events["_date"] = pd.to_datetime(events["event_date"], utc=True, errors="coerce")
    event_rows = []
    for (event_name, event_date), group in events.groupby(["event_name", "_date"], dropna=False):
        sample = group[group.get("status", pd.Series(index=group.index, dtype=str)).isin(["Correct", "Incorrect"])]
        correct = int(sample["status"].eq("Correct").sum()) if len(sample) else 0
        event_rows.append({
            "Event": event_name,
            "Date": event_date.strftime("%d %b %Y") if pd.notna(event_date) else "—",
            "Record": f"{correct}-{len(sample)-correct}" if len(sample) else "Pending",
            "Accuracy": f"{correct/len(sample)*100:.1f}%" if len(sample) else "—",
            "Fights tracked": len(group),
        })
    if event_rows:
        st.dataframe(pd.DataFrame(event_rows).sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
else:
    st.info("Event names and dates are not yet available in this tracker export.")

st.divider()
st.subheader("Full prediction ledger")
display = history.copy()
rename = {
    "event_name": "Event", "event_date": "Event date", "bout": "Fight",
    "predicted_winner": "Predicted winner", "confidence": "Confidence %",
    "predicted_method": "Predicted method", "predicted_over_1_5": "Over 1.5 %",
    "predicted_over_2_5": "Over 2.5 %", "predicted_odds": "Odds snapshot",
    "odds_bookmaker": "Bookmaker", "actual_winner": "Actual winner",
    "actual_method": "Actual method", "status": "Winner result",
    "method_status": "Method result", "over_1_5_status": "Over 1.5 result",
    "over_2_5_status": "Over 2.5 result",
}
display = display.rename(columns=rename)
st.dataframe(display, use_container_width=True, hide_index=True)
st.download_button("Download prediction ledger", history.to_csv(index=False), "ufc_edge_prediction_history.csv", "text/csv")

st.divider()
st.subheader("How to read the numbers")
st.markdown("""
- **Accuracy** is the proportion of graded predictions that were correct. It does not account for odds.
- **Profit / yield** only use recorded prices or saved market profit values. Missing prices are not guessed.
- **Pending** predictions have not yet been settled. **Void** outcomes, including draws or no-contests where applicable, are excluded from win/loss accuracy.
- A strong historical hit rate does not automatically mean a profitable betting strategy. Price, sample size and calibration matter.
""")
st.warning("Research tool only. Treat experimental markets as unproven until they beat appropriate chronological baselines and show stable out-of-sample performance.")
