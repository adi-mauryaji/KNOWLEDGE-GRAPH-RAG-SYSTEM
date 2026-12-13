"""Cached reads of the backend.

`api_client.py` stays free of Streamlit so it can be read and tested on its
own; this module is the Streamlit-facing layer that decides how often those
calls are allowed to happen.

It exists because the pages used to build an `APIClient` and call
`/documents` at module scope, which meant every rerun - every keystroke in a
filter, every click - was a fresh HTTP round trip per page. The TTLs below are
short on purpose: ingestion runs in the background, so the document list has
to go stale quickly, but not on every widget interaction.
"""

from __future__ import annotations

import streamlit as st

from utils.api_client import APIClient


@st.cache_resource(show_spinner=False)
def client() -> APIClient:
    """One client for the session. It holds no connection - `APIClient` opens a
    short-lived `httpx.Client` per call - so this only avoids rebuilding the
    header dict and re-reading the environment on every rerun."""
    return APIClient()


@st.cache_data(ttl=10, show_spinner=False)
def backend_is_up() -> bool:
    """Gate for the whole app, so a dead backend is reported once rather than
    as four different failures on four pages. Cached briefly because the entry
    script re-runs on every interaction and the check costs a round trip."""
    return client().health_check()


@st.cache_data(ttl=15, show_spinner=False)
def documents() -> list[dict]:
    """The document list. Fifteen seconds is short enough that a document
    finishing ingestion shows up without the user wondering, and long enough
    that typing in a filter does not re-fetch it."""
    return client().get_documents()


def forget_documents() -> None:
    """Drop the cached list now, for the moments when waiting out the TTL would
    be wrong: just after an upload, and when the user explicitly refreshes."""
    documents.clear()


def completed(docs: list[dict]) -> list[dict]:
    """Documents that finished ingesting. Only these can be searched, so this
    is the set the Ask and Graph pages are allowed to offer."""
    return [d for d in docs if d.get("status") == "completed"]
