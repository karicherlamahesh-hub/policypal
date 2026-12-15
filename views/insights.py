"""Insights page: what employees ask and how PolicyPal is doing.

Reads logs/events.jsonl. Useful for HR: the "Couldn't answer" table
shows which topics are missing from the policies.
"""

import pandas as pd
import streamlit as st

from policypal import config
from policypal.logger import read_events

st.set_page_config(page_title=f"{config.BOT_NAME} Insights", page_icon="📊", layout="wide")
st.title("📊 PolicyPal Insights")

events = read_events()
answers = [e for e in events if e.get("kind") == "answer"]
feedback = [e for e in events if e.get("kind") == "feedback"]

if not answers:
    st.info("No questions yet. Ask PolicyPal something on the chat page, then come back here.")
    st.stop()

df = pd.DataFrame(answers)
df["time"] = pd.to_datetime(df["time"])


def cost(row) -> float:
    price_in, price_out = config.PRICE_PER_MILLION.get(row.get("model"), (0.0, 0.0))
    return (row.get("input_tokens", 0) * price_in + row.get("output_tokens", 0) * price_out) / 1_000_000


df["cost_usd"] = df.apply(cost, axis=1)
helpful = sum(1 for f in feedback if f.get("helpful"))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Questions", len(df))
c2.metric("Couldn't answer", f"{df['not_found'].mean():.0%}")
c3.metric("Avg. response time", f"{df['total_seconds'].mean():.1f}s")
c4.metric("Thumbs up", f"{helpful}/{len(feedback)}" if feedback else "none yet")
c5.metric("Claude cost (est.)", f"${df['cost_usd'].sum():.3f}")

st.subheader("Questions per day")
st.bar_chart(df.set_index("time").resample("D").size().rename("questions"))

left, right = st.columns(2)
with left:
    st.subheader("Most-used policies")
    sources = [s["label"].split(",")[0] for row in answers for s in row.get("sources", [])[:1]]
    if sources:
        st.bar_chart(pd.Series(sources).value_counts().rename("top source"))
with right:
    st.subheader("Privacy filter")
    redacted = df["redacted"].apply(lambda d: bool(d)).sum()
    st.metric("Questions with personal data hidden", int(redacted))
    errors = df["error"].notna().sum() if "error" in df else 0
    st.metric("Errors", int(errors))

st.subheader("❓ Questions PolicyPal couldn't answer")
st.caption("These may be gaps in the policies that HR should cover.")
missing = df[df["not_found"]][["time", "question", "role"]].sort_values("time", ascending=False)
st.dataframe(missing, width="stretch", hide_index=True)

st.subheader("All questions")
st.dataframe(
    df[["time", "question", "search_query", "role", "total_seconds", "input_tokens", "output_tokens", "cost_usd"]]
    .sort_values("time", ascending=False),
    width="stretch", hide_index=True,
)
