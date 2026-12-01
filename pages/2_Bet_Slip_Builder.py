from pathlib import Path
from datetime import datetime, timezone
import math

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PICKS_FILE = ROOT / "data" / "prop_pick_history.csv"

st.set_page_config(page_title="NBA Edge | Bet Slip Builder", page_icon="🏀", layout="wide")
st.title("NBA Edge · Bet Slip Builder")
st.caption("Build one multi-selection bet draft from NBA Edge's eligible player-prop picks. You remain in control of placing it.")

if not PICKS_FILE.exists():
    st.info("No archived picks yet. Eligible pre-game recommendations will appear here after NBA Edge has generated and archived them.")
    st.stop()

try:
    picks = pd.read_csv(PICKS_FILE)
except Exception as exc:
    st.error(f"Could not read the pick history: {exc}")
    st.stop()

required = {"player", "market", "side", "line", "confidence_pct"}
missing = required - set(picks.columns)
if missing:
    st.error("The pick-history file is missing required columns: " + ", ".join(sorted(missing)))
    st.stop()

# Only show unsettled picks, and exclude events whose start time has passed.
if "Actual result" in picks.columns:
    picks = picks[picks["Actual result"].fillna("Pending").astype(str).str.lower().eq("pending")].copy()

now = pd.Timestamp.now(tz="UTC")
if "game_time_utc" in picks.columns:
    starts = pd.to_datetime(picks["game_time_utc"], utc=True, errors="coerce")
    picks = picks[starts.isna() | (starts > now)].copy()
elif "game_date" in picks.columns:
    dates = pd.to_datetime(picks["game_date"], errors="coerce")
    picks = picks[dates.isna() | (dates.dt.date >= now.date())].copy()

if picks.empty:
    st.info("There are no unsettled future picks available to build a bet from right now.")
    st.stop()

for col in ["team", "opponent", "game_date"]:
    if col not in picks.columns:
        picks[col] = ""

picks["line"] = pd.to_numeric(picks["line"], errors="coerce")
picks["confidence_pct"] = pd.to_numeric(picks["confidence_pct"], errors="coerce")
picks = picks.dropna(subset=["line"]).copy()
picks = picks.sort_values("confidence_pct", ascending=False)

def market_label(value):
    return str(value).strip().title()

picks["market_display"] = picks["market"].map(market_label)
picks["selection"] = picks.apply(
    lambda r: (
        f"{r['player']} | {r['market_display']} | {r['side']} {r['line']:g} "
        f"| {r.get('team', '')} vs {r.get('opponent', '')}"
    ),
    axis=1,
)
# Keep the latest copy of duplicate archived recommendations.
picks = picks.drop_duplicates("selection", keep="last").reset_index(drop=True)
labels = picks["selection"].tolist()

st.markdown("### 1. Choose your selections")
st.caption("Select multiple props to assemble one bet. Picks include both Over and Under recommendations.")
selected = st.multiselect(
    "Available NBA Edge picks",
    options=labels,
    default=[],
    help="Choose the player props you want to include in this bet.",
)

stake = st.number_input("Stake (£)", min_value=0.10, max_value=1000.00, value=5.00, step=1.00, format="%.2f")

if not selected:
    st.info("Choose two or more selections to build a multiple. You can also select one for a single.")
    st.stop()

chosen = picks[picks["selection"].isin(selected)].copy()
st.markdown("### 2. Add the prices shown by Sky Bet")
st.caption("Enter the current decimal odds from Sky Bet. NBA Edge does not fetch or invent bookmaker prices.")
odds_frame = chosen[["selection", "player", "market_display", "side", "line", "confidence_pct"]].copy()
odds_frame = odds_frame.rename(columns={
    "selection": "Selection",
    "player": "Player",
    "market_display": "Market",
    "side": "Side",
    "line": "Line",
    "confidence_pct": "Model confidence (%)",
})
odds_frame["Sky Bet odds"] = pd.NA
edited = st.data_editor(
    odds_frame,
    hide_index=True,
    width="stretch",
    disabled=["Selection", "Player", "Market", "Side", "Line", "Model confidence (%)"],
    column_config={
        "Sky Bet odds": st.column_config.NumberColumn(
            "Sky Bet decimal odds", min_value=1.01, max_value=100.0,
            step=0.01, format="%.2f",
        ),
        "Model confidence (%)": st.column_config.NumberColumn(format="%.1f%%"),
    },
    key="nba_edge_bet_slip_prices",
)

entered = pd.to_numeric(edited["Sky Bet odds"], errors="coerce")
all_priced = len(entered) > 0 and entered.notna().all() and (entered >= 1.01).all()
combined_odds = float(entered.prod()) if all_priced else None
st.markdown("### 3. Bet summary")
if combined_odds is not None:
    potential_return = stake * combined_odds
    st.metric("Combined decimal odds", f"{combined_odds:.2f}")
    st.metric("Potential return", f"£{potential_return:.2f}", f"Potential profit £{potential_return - stake:.2f}")
else:
    st.info("Enter valid odds for every selection to calculate the combined price and potential return.")

summary_lines = [
    "NBA EDGE BET DRAFT",
    f"Stake: £{stake:.2f}",
    f"Selections: {len(chosen)}",
]
for _, row in edited.iterrows():
    price = pd.to_numeric(pd.Series([row["Sky Bet odds"]]), errors="coerce").iloc[0]
    price_text = f" @ {price:.2f}" if pd.notna(price) and price >= 1.01 else " @ odds to confirm"
    summary_lines.append(
        f"- {row['Player']} | {row['Market']} | {row['Side']} {float(row['Line']):g}{price_text}"
    )
if combined_odds is not None:
    summary_lines.extend([
        f"Combined odds: {combined_odds:.2f}",
        f"Potential return: £{stake * combined_odds:.2f}",
    ])
summary = "\n".join(summary_lines)

st.code(summary, language="text")
st.download_button(
    "Download bet draft",
    data=summary,
    file_name="nba_edge_bet_draft.txt",
    mime="text/plain",
    use_container_width=True,
)
st.link_button("Open Sky Bet", "https://www.skybet.com/", use_container_width=True)

st.warning(
    "Sky Bet does not provide NBA Edge with a documented public method to preload a complete betslip. "
    "This builder prepares all selections and prices together, but the link above opens Sky Bet only. "
    "You must add the selections there, verify the live prices and rules, and place the bet manually. "
    "Combined odds and returns are estimates based on the prices you enter; bookmaker multiples may be treated differently."
)
