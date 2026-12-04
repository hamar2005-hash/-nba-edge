from pathlib import Path
import re
import unicodedata

import pandas as pd
import streamlit as st

st.set_page_config(page_title="UFC Edge | Fight Centre", page_icon="🥊", layout="wide")

DATA_BASE = "https://raw.githubusercontent.com/Sam-Armstrong/UFC-Almanac/main/data"
DATA_FILES = {
    "results": f"{DATA_BASE}/FightResults.csv",
    "stats": f"{DATA_BASE}/FightStats.csv",
    "profiles": f"{DATA_BASE}/FighterData.csv",
}

st.markdown("""
<style>
.stApp { background:#090d12; color:#edf1f5; }
.block-container { max-width:1400px; padding-top:1.4rem; }
.fc-hero { padding:24px 28px; border:1px solid #303b48; border-radius:16px; background:linear-gradient(110deg,#1a2531,#10161e 70%); margin-bottom:20px; }
.fc-kicker { color:#f07845; font-size:.72rem; letter-spacing:.16em; font-weight:800; text-transform:uppercase; }
.fc-title { color:#fff; font-size:2.35rem; font-weight:850; letter-spacing:-.05em; margin:.25rem 0; }
.fc-sub { color:#aab5c1; }
[data-testid="stMetric"] { background:#151d26; border:1px solid #2b3541; border-radius:10px; padding:12px 15px; }
</style>
<div class="fc-hero">
 <div class="fc-kicker">UFC Edge · Fight intelligence</div>
 <div class="fc-title">FIGHT CENTRE</div>
 <div class="fc-sub">A data-led scouting room for fighter profiles, recent form and stylistic matchups.</div>
</div>
""", unsafe_allow_html=True)

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_csv(url):
    import requests
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pd.read_csv(pd.io.common.BytesIO(response.content))

def fighter_key(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return " ".join("".join(ch for ch in value if ch.isalnum() or ch.isspace()).split())

def numeric(value):
    result = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(result) else float(result)

@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def prepare_data():
    results = load_csv(DATA_FILES["results"])
    stats = load_csv(DATA_FILES["stats"])
    profiles = load_csv(DATA_FILES["profiles"])
    results = results.copy()
    results["date_parsed"] = pd.to_datetime(results["Date"], dayfirst=True, errors="coerce")
    results["result_num"] = pd.to_numeric(results["Result"], errors="coerce")
    stats = stats.copy()
    stats["date_parsed"] = pd.to_datetime(stats["Date"], dayfirst=True, errors="coerce")
    stats["fighter_key"] = stats["Name"].map(fighter_key)
    profiles = profiles.copy()
    profiles["fighter_key"] = profiles["Name"].map(fighter_key)
    profiles = profiles.drop_duplicates("fighter_key", keep="last").set_index("fighter_key", drop=False)
    return results, stats, profiles

try:
    with st.spinner("Loading fighter profiles and historical fight data…"):
        results, fight_stats, profiles = prepare_data()
except Exception as exc:
    st.error(f"Fight Centre data could not be loaded: {exc}")
    st.stop()

names = sorted(profiles["Name"].dropna().astype(str).unique().tolist())
if len(names) < 2:
    st.warning("The fighter profile feed does not currently contain enough profiles.")
    st.stop()

st.caption(f"Database: {len(names):,} fighter profiles · {len(results):,} historical results · {len(fight_stats):,} fighter-stat rows. Source: UFC-Almanac / UFCStats.")
left_pick, right_pick = st.columns(2)
with left_pick:
    fighter_a = st.selectbox("Select fighter", names, index=names.index("Ian Machado Garry") if "Ian Machado Garry" in names else 0, key="fc_fighter_a")
with right_pick:
    default_b = names.index("Yaroslav Amosov") if "Yaroslav Amosov" in names else min(1, len(names)-1)
    fighter_b = st.selectbox("Compare against", names, index=default_b, key="fc_fighter_b")

if fighter_a == fighter_b:
    st.warning("Choose two different fighters to build a matchup.")
    st.stop()

a_key, b_key = fighter_key(fighter_a), fighter_key(fighter_b)
a = profiles.loc[a_key]
b = profiles.loc[b_key]

def profile_value(row, field, suffix=""):
    value = numeric(row.get(field))
    if value is None:
        return "—"
    if field in ("Height", "Reach"):
        return f"{value:.1f} cm" if field == "Height" else f'{value:.1f}"'
    if field == "Weight":
        return f"{value:.0f} lb"
    if field == "Age":
        return f"{value:.0f}"
    if field in ("StrAcc", "StrDef", "TDAcc", "TDDef"):
        return f"{value:.0f}%"
    return f"{value:.2f}{suffix}"

st.divider()
st.subheader("Head-to-head profile")
col_a, middle, col_b = st.columns([5, 1, 5])
with col_a:
    st.markdown(f"### {fighter_a}")
    record = f"{int(numeric(a.get('Wins')) or 0)}-{int(numeric(a.get('Losses')) or 0)}-{int(numeric(a.get('Draws')) or 0)}"
    st.metric("Professional record", record)
    st.caption(f"Stance: {a.get('Stance', 'Not supplied')}")
with middle:
    st.markdown("<div style='text-align:center;padding-top:45px;font-size:1.4rem;color:#f07845;font-weight:900'>VS</div>", unsafe_allow_html=True)
with col_b:
    st.markdown(f"### {fighter_b}")
    record = f"{int(numeric(b.get('Wins')) or 0)}-{int(numeric(b.get('Losses')) or 0)}-{int(numeric(b.get('Draws')) or 0)}"
    st.metric("Professional record", record)
    st.caption(f"Stance: {b.get('Stance', 'Not supplied')}")

comparison_fields = [
    ("Age", "Age", ""), ("Height", "Height", ""), ("Reach", "Reach", ""),
    ("Weight", "Weight", ""), ("Strikes landed/min", "SLpM", ""),
    ("Striking accuracy", "StrAcc", ""), ("Strikes absorbed/min", "SApM", ""),
    ("Strike defence", "StrDef", ""), ("Takedowns/15 min", "TDAvg", ""),
    ("Takedown accuracy", "TDAcc", ""), ("Takedown defence", "TDDef", ""),
    ("Submissions/15 min", "SubAvg", ""),
]
rows = []
advantages = []
higher_is_better = {"SLpM", "StrAcc", "StrDef", "TDAvg", "TDAcc", "TDDef", "SubAvg"}
lower_is_better = {"SApM"}
for label, field, suffix in comparison_fields:
    av, bv = numeric(a.get(field)), numeric(b.get(field))
    rows.append({"Metric": label, fighter_a: profile_value(a, field, suffix), fighter_b: profile_value(b, field, suffix)})
    if av is not None and bv is not None and av != bv:
        if field in higher_is_better:
            advantages.append((fighter_a if av > bv else fighter_b, label))
        elif field in lower_is_better:
            advantages.append((fighter_a if av < bv else fighter_b, label))
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.subheader("Style matchup")
style_fields = [
    ("Striking output", "SLpM", "higher"),
    ("Striking defence", "SApM", "lower"),
    ("Takedown activity", "TDAvg", "higher"),
    ("Takedown defence", "TDDef", "higher"),
    ("Submission activity", "SubAvg", "higher"),
]
style_cols = st.columns(len(style_fields))
for col, (label, field, direction) in zip(style_cols, style_fields):
    av, bv = numeric(a.get(field)), numeric(b.get(field))
    with col:
        st.markdown(f"**{label}**")
        if av is None or bv is None:
            st.caption("Not supplied")
        elif av == bv:
            st.caption("Even")
        else:
            winner = fighter_a if ((av > bv) if direction == "higher" else (av < bv)) else fighter_b
            st.markdown(f"**{winner}**")
            st.caption(f"{av:.2f} vs {bv:.2f}")

st.caption("Style advantages are descriptive comparisons of the supplied profile rates, not a trained prediction of who wins the matchup. Rates can reflect different opponent quality, competition levels and sample sizes.")

def recent_fights(fighter_name):
    key = fighter_key(fighter_name)
    subset = results[
        results["Fighter 1"].map(fighter_key).eq(key)
        | results["Fighter 2"].map(fighter_key).eq(key)
    ].copy()
    subset = subset.sort_values("date_parsed", ascending=False).head(5)
    output = []
    for _, fight in subset.iterrows():
        first = str(fight["Fighter 1"])
        second = str(fight["Fighter 2"])
        opponent = second if fighter_key(first) == key else first
        outcome = int(fight["result_num"]) if pd.notna(fight["result_num"]) else 0
        if outcome == 3:
            result = "Draw"
        elif outcome in (1, 2):
            won = (outcome == 1 and fighter_key(first) == key) or (outcome == 2 and fighter_key(second) == key)
            result = "Win" if won else "Loss"
        else:
            result = "Unknown"
        output.append({
            "Date": fight["date_parsed"].strftime("%d %b %Y") if pd.notna(fight["date_parsed"]) else "—",
            "Opponent": opponent,
            "Result": result,
            "Method": fight.get("Method", "—"),
        })
    return pd.DataFrame(output)

st.divider()
st.subheader("Recent form · last five fights")
recent_a, recent_b = st.columns(2)
with recent_a:
    st.markdown(f"**{fighter_a}**")
    history_a = recent_fights(fighter_a)
    if history_a.empty:
        st.info("No recent fight history matched.")
    else:
        st.dataframe(history_a, use_container_width=True, hide_index=True)
        wins = int((history_a["Result"] == "Win").sum())
        st.caption(f"Last-five record: {wins}-{int((history_a['Result'] == 'Loss').sum())}")
with recent_b:
    st.markdown(f"**{fighter_b}**")
    history_b = recent_fights(fighter_b)
    if history_b.empty:
        st.info("No recent fight history matched.")
    else:
        st.dataframe(history_b, use_container_width=True, hide_index=True)
        wins = int((history_b["Result"] == "Win").sum())
        st.caption(f"Last-five record: {wins}-{int((history_b['Result'] == 'Loss').sum())}")

st.divider()
st.subheader("Fight-stat detail")
st.caption("Per-fight averages below are calculated from the historical fighter-stat feed. They are not adjusted for opponent strength or scheduled fight length.")
stat_fields = [
    ("Sig Strikes Landed", "Significant strikes landed"),
    ("Sig Strikes Attempted", "Significant strikes attempted"),
    ("Sig Strikes Absorbed", "Significant strikes absorbed"),
    ("Takedowns", "Takedowns"),
    ("Takedown Attempts", "Takedown attempts"),
    ("Got Taken Down", "Times taken down"),
    ("Submission Attempts", "Submission attempts"),
    ("Knockdowns", "Knockdowns"),
]
def stat_summary(name):
    rows = fight_stats[fight_stats["fighter_key"].eq(fighter_key(name))].copy()
    output = []
    for field, label in stat_fields:
        values = pd.to_numeric(rows[field], errors="coerce") if field in rows.columns else pd.Series(dtype=float)
        output.append({"Statistic": label, "Per-fight average": round(float(values.mean()), 2) if values.notna().any() else None, "Total": int(values.sum()) if values.notna().any() else None})
    return pd.DataFrame(output), len(rows)
stats_a, count_a = stat_summary(fighter_a)
stats_b, count_b = stat_summary(fighter_b)
s1, s2 = st.columns(2)
with s1:
    st.markdown(f"**{fighter_a}** · {count_a} stat records")
    st.dataframe(stats_a, use_container_width=True, hide_index=True)
with s2:
    st.markdown(f"**{fighter_b}** · {count_b} stat records")
    st.dataframe(stats_b, use_container_width=True, hide_index=True)

st.info("Fight Centre uses public historical records and profile statistics. Missing values remain blank rather than being estimated. The existing UFC Edge winner, method and round models remain on the UFC Dashboard and Predictions pages.")
