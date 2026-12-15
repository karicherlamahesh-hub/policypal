"""PolicyPal entry point.

Start it with:   python -m streamlit run app.py
Then open http://localhost:8501 in your browser.

This file only sets up the menu on the left. The chat screen is in
chat.py and the dashboard is in views/insights.py.
"""

import streamlit as st

st.navigation([
    st.Page("chat.py", title="Chat", icon="💬", default=True),
    st.Page("views/insights.py", title="Insights", icon="📊"),
]).run()
