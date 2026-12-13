"""Streamlit chat UI: ask a question, get a grounded answer, and inspect the source chunks."""

import os

import streamlit as st
from dotenv import load_dotenv
from google.genai import errors

from rag import answer
from store import RATE_LIMIT_CODE, build_index, get_client, get_collection

KEY_NAME = "GEMINI_API_KEY"


def load_api_key() -> bool:
    """Make the key available in the environment from .env or st.secrets; return whether it was found."""
    load_dotenv()
    if os.environ.get(KEY_NAME):
        return True
    try:
        os.environ[KEY_NAME] = st.secrets[KEY_NAME]
    except (KeyError, FileNotFoundError):
        return False
    return True


@st.cache_resource(show_spinner="Building the index from the PDFs (first run only)...")
def ensure_index() -> None:
    """Build the vector index once per server process if the persisted collection is empty."""
    if get_collection().count() == 0:
        build_index(get_client())


def friendly_message(error: errors.APIError) -> str:
    """Turn a Gemini API error into a short message for the user, without exposing error details."""
    if error.code == RATE_LIMIT_CODE:
        return "The Gemini API is rate limiting requests right now. Please wait a minute and try again."
    return "The Gemini API returned an error. Please try again in a moment."


def show_sources(chunks: list[dict]) -> None:
    """Show each retrieved chunk's file, page and text inside an expandable section."""
    with st.expander("Sources"):
        for rank, chunk in enumerate(chunks, start=1):
            st.markdown(f"**#{rank} · {chunk['file']} · page {chunk['page']}**")
            st.text(chunk["text"])


def main() -> None:
    """Render the page, index the PDFs if needed, and answer the submitted question."""
    st.title("DocQA")
    st.caption("Ask a question about the PDFs in data/. Answers come only from those documents.")

    if not load_api_key():
        st.error(f"{KEY_NAME} is not set. Add it to .env locally, or to the app's secrets on Streamlit Cloud.")
        st.stop()

    question = st.chat_input("Ask a question about the documents")
    try:
        ensure_index()
        if question:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"), st.spinner("Searching the documents..."):
                text, chunks = answer(question)
                st.write(text)
                show_sources(chunks)
    except errors.APIError as error:
        st.error(friendly_message(error))


if __name__ == "__main__":
    main()
