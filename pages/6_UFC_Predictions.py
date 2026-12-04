from io import BytesIO

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="UFC Edge | Predictions", page_icon="🎯", layout="wide")

DATA_BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
RESULTS_URL = f"{DATA_BASE}/FightResults.csv"
STATS_URL = f"{DATA_BASE}/FightStats.csv"
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"

st.markdown("""
<style>
.stApp { background:#090d12; color:#edf1f5; }
.block-container { max-width:1400px; padding-top:1.4rem; }
.pr-hero { padding:24px 28px; border:1px solid #303b48; border-radius:16px; background:linear-gradient(110deg,#1a2531,#10161e 70%); margin-bottom:20px; }
.pr-kicker { color:#f07845; font-size:.72rem; letter-spacing:.16em; font-weight:800; text-transform:uppercase; }
.pr-title { color:#fff; font-size:2.35rem; font-weight:850; letter-spacing:-.05em; margin:.25rem 0; }
.pr-sub { color:#aab5c1; }
[data-testid="stMetric"] { background:#151d26; border:1px solid #2b3541; border-radius:10px; padding:12px 15px; }
</style>
<div class="pr-hero">
 <div class="pr-kicker">UFC Edge · Fight forecasts</div>
 <div class="pr-title">PREDICTIONS</div>
 <div class="pr-sub">Winner probabilities, method-of-victory estimates and round-duration forecasts from the existing UFC Edge models.</div>
</div>
""", unsafe_allow_html=True)

@st.cache_data(ttl=30 * 60, show_spinner=False)
def load_cards():
    response = requests.get(SCOREBOARD_URL, headers={"User-Agent": "Mozilla/5.0 UFC-Edge/1.0"}, timeout=25)
    response.raise_for_status()
    payload = response.json()
    events = []
    now = pd.Timestamp.now(tz="UTC")
    for event in payload.get("events", []):
        date = pd.to_datetime(event.get("date"), utc=True, errors="coerce")
        if pd.isna(date) or date < now - pd.Timedelta(days=1):
            continue
        bouts = []
        for competition in event.get("competitions", []):
            competitors = competition.get("competitors", [])
            names = []
            for competitor in competitors:
                athlete = competitor.get("athlete") or {}
                name = athlete.get("displayName") or athlete.get("fullName") or competitor.get("displayName") or competitor.get("name")
                if name:
                    names.append(str(name))
            if len(names) >= 2:
                bouts.append({"Fighter 1": names[0], "Fighter 2": names[1], "Bout": f"{names[0]} vs {names[1]}"})
        if bouts:
            events.append({"name": event.get("name") or event.get("shortName") or "UFC event", "date": date, "bouts": bouts})
    return sorted(events, key=lambda item: item["date"])

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_csv(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pd.read_csv(BytesIO(response.content))

try:
    cards = load_cards()
except Exception as exc:
    st.error(f"Upcoming UFC schedule could not be loaded: {exc}")
    cards = []

if not cards:
    st.info("No upcoming event with confirmed bouts is currently available from the schedule feed.")
    st.stop()

labels = [f"{card['name']} · {card['date'].tz_convert('Europe/London').strftime('%a %d %b %Y')}" for card in cards]
selected = st.selectbox("Select event", labels)
card = cards[labels.index(selected)]
st.caption(f"{len(card['bouts'])} listed bouts · Schedule source: ESPN")

try:
    results = load_csv(RESULTS_URL)
    stats = load_csv(STATS_URL)
except Exception as exc:
    st.error(f"Historical model data could not be loaded: {exc}")
    st.stop()

if "ufc_predictions_model" not in st.session_state:
    try:
        import ufc_model
        with st.spinner("Training the chronological winner model…"):
            model, metrics, snapshot, _ = ufc_model.train_and_evaluate(results)
        st.session_state["ufc_predictions_model"] = model
        st.session_state["ufc_predictions_metrics"] = metrics
        st.session_state["ufc_predictions_snapshot"] = snapshot
    except Exception as exc:
        st.error(f"Winner model could not be prepared: {exc}")
        st.stop()

if "ufc_predictions_aux" not in st.session_state:
    try:
        import ufc_model
        with st.spinner("Preparing method and round-duration models…"):
            models, metrics, snapshot, _ = ufc_model.train_method_and_round_models(results, stats)
        st.session_state["ufc_predictions_aux"] = models
        st.session_state["ufc_predictions_aux_metrics"] = metrics
        st.session_state["ufc_predictions_aux_snapshot"] = snapshot
    except Exception as exc:
        st.warning(f"Method and round forecasts are unavailable: {exc}")
        st.session_state["ufc_predictions_aux"] = {}

import ufc_model
winner_predictions = ufc_model.predict_matchups(
    st.session_state["ufc_predictions_model"],
    st.session_state["ufc_predictions_snapshot"],
    card["bouts"],
)
if winner_predictions.empty:
    st.info("No predictions could be generated for the selected event.")
    st.stop()

aux_predictions = pd.DataFrame()
aux_snapshot = st.session_state.get("ufc_predictions_aux_snapshot", {})
if st.session_state.get("ufc_predictions_aux"):
    aux_predictions = ufc_model.predict_auxiliary_matchups(
        st.session_state["ufc_predictions_aux"],
        aux_snapshot,
        card["bouts"],
    )

combined = winner_predictions.merge(aux_predictions, on="Bout", how="left") if not aux_predictions.empty else winner_predictions.copy()

# Split the fight-level winner probability into fighter-specific method outcomes.
# Each fighter's historical win-method profile supplies the method mix; the winner
# model supplies the chance that the fighter wins. This is an interpretable blend,
# not a separately trained or independently calibrated six-class model.
def fighter_method_shares(fighter_name):
    neutral = {"ko_win": 1/3, "sub_win": 1/3, "decision_win": 1/3}
    profile = aux_snapshot.get(ufc_model._fighter_key(fighter_name), neutral)
    shares = {
        "KO/TKO": max(0.0, float(profile.get("ko_win", 1/3))),
        "Submission": max(0.0, float(profile.get("sub_win", 1/3))),
        "Decision": max(0.0, float(profile.get("decision_win", 1/3))),
    }
    total = sum(shares.values())
    return {key: value / total for key, value in shares.items()} if total else {
        "KO/TKO": 1/3, "Submission": 1/3, "Decision": 1/3
    }

for index, prediction in combined.iterrows():
    names = str(prediction["Bout"]).split(" vs ", 1)
    if len(names) != 2:
        continue
    fighter_a, fighter_b = names
    probability_a = pd.to_numeric(
        pd.Series([prediction.get(f"{fighter_a} win %")]), errors="coerce"
    ).iloc[0]
    probability_b = pd.to_numeric(
        pd.Series([prediction.get(f"{fighter_b} win %")]), errors="coerce"
    ).iloc[0]
    if pd.isna(probability_a) or pd.isna(probability_b):
        continue
    shares_a, shares_b = fighter_method_shares(fighter_a), fighter_method_shares(fighter_b)
    for method_name in ("KO/TKO", "Submission", "Decision"):
        combined.at[index, f"{fighter_a} {method_name} win %"] = round(
            float(probability_a) * shares_a[method_name], 1
        )
        combined.at[index, f"{fighter_b} {method_name} win %"] = round(
            float(probability_b) * shares_b[method_name], 1
        )

st.divider()
st.subheader("Full-card predictions")
st.caption("Win probabilities are model estimates, not betting recommendations. Missing fighter history is flagged and debutant probabilities should be treated cautiously.")

for _, row in combined.iterrows():
    with st.container(border=True):
        st.markdown(f"**{row['Bout']}**")
        c1, c2, c3 = st.columns(3)
        c1.metric(str(row["Predicted winner"]), f"{row['Confidence']:.1f}% confidence")
        fighter_names = str(row["Bout"]).split(" vs ", 1)
        p1 = row.get(f"{fighter_names[0]} win %") if len(fighter_names) == 2 else None
        p2 = row.get(f"{fighter_names[1]} win %") if len(fighter_names) == 2 else None
        c2.metric("Fighter 1 win probability", f"{float(p1):.1f}%" if pd.notna(p1) else "—")
        c3.metric("Fighter 2 win probability", f"{float(p2):.1f}%" if pd.notna(p2) else "—")
        method = row.get("Most likely method")
        if pd.notna(method):
            method_cols = st.columns(4)
            method_cols[0].metric("Most likely fight method", str(method))
            for col, key in zip(method_cols[1:], ("KO/TKO %", "Submission %", "Decision %")):
                value = row.get(key)
                col.metric(key.replace(" %", ""), f"{float(value):.1f}%" if pd.notna(value) else "—")

        st.markdown("**Method of victory by fighter**")
        method_a, method_b = st.columns(2)
        for fighter, panel in zip(fighter_names, (method_a, method_b)):
            with panel:
                st.caption(fighter)
                method_tiles = st.columns(3)
                for tile, method_name in zip(method_tiles, ("KO/TKO", "Submission", "Decision")):
                    value = row.get(f"{fighter} {method_name} win %")
                    tile.metric(method_name, f"{float(value):.1f}%" if pd.notna(value) else "—")
        st.caption("Fighter-specific method estimates combine each fighter's historical win-method mix with the winner model's win probability. They are derived estimates, not separately calibrated predictions.")

        round_cols = st.columns(4)
        for col, key in zip(round_cols, ("Over 1.5 %", "Under 1.5 %", "Over 2.5 %", "Under 2.5 %")):
            value = row.get(key)
            col.metric(key.replace(" %", ""), f"{float(value):.1f}%" if pd.notna(value) else "—")
        warning = row.get("Data warning")
        if pd.isna(warning) or str(warning).strip() == "Both fighters have historical profiles":
            warning = row.get("Style data warning")
        if pd.notna(warning) and str(warning).strip() and str(warning).strip() != "Both fighters have historical profiles":
            st.warning(str(warning))

st.divider()
st.subheader("Strongest winner leans")
top = winner_predictions.sort_values("Confidence", ascending=False).head(5)
st.dataframe(top[["Bout", "Predicted winner", "Confidence", "Data warning"]], use_container_width=True, hide_index=True)
st.caption("This ranks model confidence only. A high-confidence prediction is not necessarily good value at a bookmaker's price.")

with st.expander("Model validation context"):
    metrics = st.session_state.get("ufc_predictions_metrics", {})
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chronological holdout accuracy", f"{metrics.get('accuracy', 0)*100:.1f}%")
        m2.metric("Log loss", f"{metrics.get('log_loss', 0):.3f}")
        m3.metric("Brier score", f"{metrics.get('brier', 0):.3f}")
        m4.metric("Untouched test fights", f"{metrics.get('test_fights', 0):,}")
        st.caption("Validation figures are from a later-in-time holdout. They are not the predicted probability of any individual fight.")
    aux_metrics = st.session_state.get("ufc_predictions_aux_metrics", {})
    if aux_metrics:
        st.write("Auxiliary model benchmark status")
        for market, info in aux_metrics.get("rounds", {}).items():
            st.write(f"Over/Under {market}: {'Passed benchmark' if info.get('passed') else 'Experimental / benchmark not passed' if info.get('available') else info.get('reason', 'Unavailable')}")
        method_info = aux_metrics.get("method", {})
        if method_info:
            st.write(f"Method model: {'Passed benchmark' if method_info.get('passed') else 'Experimental / benchmark not passed' if method_info.get('available') else method_info.get('reason', 'Unavailable')}")

st.warning("UFC Edge is a research model. Method and round markets remain experimental unless they pass their untouched chronological benchmark checks.")
