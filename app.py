"""PolicyPal entry point.

Start it with:   python -m streamlit run app.py
Then open http://localhost:8501 in your browser.

This file loads secrets, shows the password screen (when a password is
set) and the menu on the left. The chat screen is in chat.py and the
dashboard is in views/insights.py.
"""

import hmac
import os

import streamlit as st

# On Streamlit Community Cloud, settings live in the app's "Secrets" box.
# Copy them into environment variables so the rest of PolicyPal can read
# them the same way as on your own computer or in Codespaces.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ.setdefault(key, str(value))
except Exception:  # no secrets file: running locally or in Codespaces
    pass

st.set_page_config(page_title="PolicyPal", page_icon="💬", layout="centered")


def password_ok() -> bool:
    """Show a password box when POLICYPAL_PASSWORD is set."""
    password = os.getenv("POLICYPAL_PASSWORD", "")
    if not password or st.session_state.get("signed_in"):
        return True
    st.title("💬 PolicyPal")
    st.write("A demo AI policy assistant for a fictional immigration firm. Please enter the access password.")
    with st.form("sign_in"):
        attempt = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if hmac.compare_digest(attempt.encode(), password.encode()):
                st.session_state.signed_in = True
                st.rerun()
            st.error("Wrong password. Please try again.")
    return False


if not password_ok():
    st.stop()

st.navigation([
    st.Page("chat.py", title="Chat", icon="💬", default=True),
    st.Page("views/insights.py", title="Insights", icon="📊"),
]).run()
