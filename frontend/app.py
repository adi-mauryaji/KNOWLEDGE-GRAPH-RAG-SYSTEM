"""Entry point and router.

Streamlit re-runs this file on every interaction, so it holds only what every
page needs: the page config, the navigation, and the one check that decides
whether any page can work at all.

The app used to rely on the `pages/` directory, which took each page's label
from its filename - so the sidebar's first entry read "app", and the others
carried their sort-order prefixes. `st.navigation` names them instead.
"""

import streamlit as st

from utils.data import backend_is_up

st.set_page_config(
    page_title="Knowledge graph RAG",
    page_icon=":material/account_tree:",
    layout="wide",
)

navigation = st.navigation(
    [
        st.Page("app_pages/home.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("app_pages/upload.py", title="Documents", icon=":material/description:"),
        st.Page("app_pages/chat.py", title="Ask", icon=":material/forum:"),
        st.Page("app_pages/graph.py", title="Graph", icon=":material/hub:"),
    ]
)

# Checked here rather than per page, so a backend that is down is reported once
# and in one voice. Every page reads from it, so there is nothing useful to
# show behind this.
if not backend_is_up():
    st.error(
        "The API is not answering. Start it with `uvicorn main:app` from `backend/`, "
        "or `docker compose up backend`, and check that `BACKEND_API_URL` points at it.",
        icon=":material/error:",
        title="No connection to the backend",
    )
    st.stop()

navigation.run()
