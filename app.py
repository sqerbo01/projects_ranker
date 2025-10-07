# app.py
# Streamlit app to rank project ideas via pairwise (Elo) comparisons.

import random
from typing import Tuple
import pandas as pd
import streamlit as st

from utils.elo import update_elo, normalize_elos

# -----------------------------
# Config & constants
# -----------------------------
st.set_page_config(page_title="Project Picker", page_icon="🧭", layout="wide")

REQUIRED_COLUMNS = ["name", "description", "difficulty"]
DEFAULT_ELO = 1000.0
K_FACTOR = 24.0  # can tweak in sidebar

# -----------------------------
# Helpers
# -----------------------------
def load_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV missing required columns: {missing}. Found columns: {list(df.columns)}"
        )
    df["name"] = df["name"].astype(str)
    df["description"] = df["description"].astype(str)
    df["difficulty"] = df["difficulty"].astype(str)
    df = df.reset_index(drop=True)
    return df

def ensure_session(df: pd.DataFrame):
    # Use bracket access for ALL session_state keys to avoid clashes with dict methods
    if "items" not in st.session_state:
        st.session_state["items"] = df.to_dict(orient="records")
    if "elos" not in st.session_state:
        st.session_state["elos"] = {i: DEFAULT_ELO for i in range(len(st.session_state["items"]))}
    if "history" not in st.session_state:
        st.session_state["history"] = []  # (winner_idx, loser_idx, winner_idx)
    if "pairs_seen" not in st.session_state:
        st.session_state["pairs_seen"] = {}  # (min_i, max_i) -> count
    if "current_pair" not in st.session_state:
        st.session_state["current_pair"] = None
    if "k_factor" not in st.session_state:
        st.session_state["k_factor"] = K_FACTOR

def record_pair_seen(i: int, j: int):
    key = (min(i, j), max(i, j))
    st.session_state["pairs_seen"][key] = st.session_state["pairs_seen"].get(key, 0) + 1

def pick_next_pair(strategy: str = "close-elo") -> Tuple[int, int]:
    """Choose the next pair to compare."""
    n = len(st.session_state["items"])
    indices = list(range(n))
    if strategy == "random" or len(st.session_state["history"]) < n:
        i, j = random.sample(indices, 2)
        return i, j

    elos = st.session_state["elos"]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            diff = abs(elos[i] - elos[j])
            seen = st.session_state["pairs_seen"].get((i, j), 0)
            score = diff + 100 * seen  # lower is better
            pairs.append((score, i, j))
    pairs.sort(key=lambda x: x[0])
    top_k = min(10, len(pairs))
    _, i, j = random.choice(pairs[:top_k])
    return i, j

def set_new_pair():
    i, j = pick_next_pair(strategy=st.session_state.get("pair_strategy", "close-elo"))
    st.session_state["current_pair"] = (i, j)
    record_pair_seen(i, j)

def apply_choice(winner_idx: int, loser_idx: int):
    k = float(st.session_state["k_factor"])
    w_new, l_new = update_elo(st.session_state["elos"][winner_idx],
                              st.session_state["elos"][loser_idx],
                              k=k)
    st.session_state["elos"][winner_idx] = w_new
    st.session_state["elos"][loser_idx] = l_new
    st.session_state["history"].append((winner_idx, loser_idx, winner_idx))

def reset_state(keep_upload=False):
    keep_df = None
    if keep_upload and "items" in st.session_state:
        keep_df = pd.DataFrame(st.session_state["items"])
    for k in ["items", "elos", "history", "pairs_seen", "current_pair"]:
        if k in st.session_state:
            del st.session_state[k]
    if keep_df is not None:
        ensure_session(keep_df)

def export_results_df() -> pd.DataFrame:
    elos_norm = normalize_elos(st.session_state["elos"])
    rows = []
    for idx, item in enumerate(st.session_state["items"]):
        rows.append({
            "rank": None,
            "name": item["name"],
            "description": item["description"],
            "difficulty": item["difficulty"],
            "elo": round(elos_norm[idx], 1),
        })
    out = pd.DataFrame(rows).sort_values("elo", ascending=False).reset_index(drop=True)
    out["rank"] = out.index + 1
    return out

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("Upload your CSV, then compare projects 1v1 to build a ranking.")

pair_strategy = st.sidebar.selectbox("Pair selection strategy", ["close-elo", "random"], index=0)
st.session_state["pair_strategy"] = pair_strategy

k_val = st.sidebar.slider("Elo K-factor (impact per choice)", 8, 64, int(K_FACTOR), step=2)
st.session_state["k_factor"] = k_val

st.sidebar.divider()
if st.sidebar.button("🔄 Reset (keep CSV)"):
    reset_state(keep_upload=True)
    st.rerun()
if st.sidebar.button("🧼 Reset All"):
    reset_state(keep_upload=False)
    st.rerun()

# -----------------------------
# Main area
# -----------------------------
st.title("🧭 Project Picker — Pairwise Ranking")

uploaded = st.file_uploader("Upload CSV with columns: name, description, difficulty", type=["csv"])

if uploaded:
    try:
        df = load_csv(uploaded)
        ensure_session(df)
    except Exception as e:
        st.error(str(e))
        st.stop()
else:
    st.info("You can try with the included `sample_projects.csv` to see the format.")
    if st.button("Load sample_projects.csv"):
        demo_df = pd.read_csv("sample_projects.csv")
        ensure_session(demo_df)

if "items" not in st.session_state:
    st.stop()

# Progress header
left, right = st.columns(2)
with left:
    st.subheader("Your projects")
    st.write(f"Loaded **{len(st.session_state['items'])}** items.")
with right:
    st.subheader("Progress")
    st.write(f"Choices made: **{len(st.session_state['history'])}**")

# Show current ranking (live)
with st.expander("📊 Current ranking (live)"):
    results_df = export_results_df()
    st.dataframe(results_df, use_container_width=True)

# Comparison UI
st.divider()
st.subheader("Make a choice")

if st.session_state["current_pair"] is None:
    set_new_pair()

i, j = st.session_state["current_pair"]
items = st.session_state["items"]
elos = st.session_state["elos"]

col1, col2 = st.columns(2, gap="large")
with col1:
    st.markdown(f"### 🅰️ {items[i]['name']}")
    st.caption(f"Difficulty: {items[i]['difficulty']}")
    st.write(items[i]["description"])
    st.metric("Elo (live)", f"{elos[i]:.1f}")
    if st.button("Choose 🅰️", type="primary"):
        apply_choice(i, j)
        set_new_pair()
        st.rerun()

with col2:
    st.markdown(f"### 🅱️ {items[j]['name']}")
    st.caption(f"Difficulty: {items[j]['difficulty']}")
    st.write(items[j]["description"])
    st.metric("Elo (live)", f"{elos[j]:.1f}")
    if st.button("Choose 🅱️", type="primary"):
        apply_choice(j, i)
        set_new_pair()
        st.rerun()

# Skip / finish row
c1, c2, c3 = st.columns([1, 1, 3])
with c1:
    if st.button("Skip this pair"):
        set_new_pair()
        st.rerun()
with c2:
    if st.button("Finish & lock ranking"):
        final_df = export_results_df()
        st.success("Ranking locked. You can download it below.")
        st.dataframe(final_df, use_container_width=True)
        csv = final_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download ranking CSV", csv, "project_ranking.csv", "text/csv")
        st.stop()

# Tips
st.divider()
st.markdown(
    """
**Tips**
- Upload a CSV with the minimal columns: `name, description, difficulty`.
- Click choices to teach the model; it updates the Elo scores live.
- Use **Finish & lock ranking** to export the final ordered list.
"""
)
