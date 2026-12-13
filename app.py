"""Streamlit chat UI: ask a question, get a grounded answer, and inspect the source chunks."""

import os

import streamlit as st
from dotenv import load_dotenv
from google.genai import errors

from rag import answer
from store import RATE_LIMIT_CODE, build_index, get_client, get_collection
from wiki import CONTACT_NAME, MAX_ARTICLE_CHARS, WikipediaError, answer_from_wikipedia

KEY_NAME = "GEMINI_API_KEY"
PDF_CAPTION = "Ask a question about the PDFs in data/. Answers come only from those documents."
WIKIPEDIA_CAPTION = (
    "Wikipedia mode: answers come only from the top Wikipedia articles found for your question. "
    f"Only the first part of each article (about {MAX_ARTICLE_CHARS:,} characters) is searched, "
    "so details later in a long article may be missed."
)
WIKIPEDIA_CREDIT = (
    "Source: [Wikipedia](https://www.wikipedia.org/), text available under "
    "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). "
    "Follow each link to the article and its authors."
)


def load_setting(name: str) -> bool:
    """Make a setting available in the environment from .env or st.secrets; return whether it was found."""
    load_dotenv()
    if os.environ.get(name):
        return True
    try:
        os.environ[name] = st.secrets[name]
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


def show_wikipedia_sources(chunks: list[dict]) -> None:
    """Show each retrieved Wikipedia excerpt with a link to its article inside an expandable section."""
    with st.expander("Sources"):
        for rank, chunk in enumerate(chunks, start=1):
            st.markdown(f"**#{rank} · [{chunk['title']}]({chunk['url']})**")
            st.text(chunk["text"])


def render_answer(question: str, wikipedia_mode: bool) -> None:
    """Answer `question` from Wikipedia or from the PDFs and show the answer with its sources."""
    if wikipedia_mode:
        text, chunks = answer_from_wikipedia(question)
        st.write(text)
        if chunks:
            st.caption(WIKIPEDIA_CREDIT)
            show_wikipedia_sources(chunks)
    else:
        text, chunks = answer(question)
        st.write(text)
        show_sources(chunks)


def main() -> None:
    """Render the page, index the PDFs if needed, and answer the submitted question."""
    st.title("DocQA")
    wikipedia_mode = st.sidebar.toggle("Wikipedia mode", help="Answer from live Wikipedia articles instead of the PDFs.")
    st.caption(WIKIPEDIA_CAPTION if wikipedia_mode else PDF_CAPTION)

    if not load_setting(KEY_NAME):
        st.error(f"{KEY_NAME} is not set. Add it to .env locally, or to the app's secrets on Streamlit Cloud.")
        st.stop()
    if wikipedia_mode and not load_setting(CONTACT_NAME):
        st.error(
            f"{CONTACT_NAME} is not set. Wikipedia requires a contact (an email or URL) in the User-Agent. "
            "Add it to .env locally, or to the app's secrets on Streamlit Cloud."
        )
        st.stop()

    question = st.chat_input("Ask a question about Wikipedia" if wikipedia_mode else "Ask a question about the documents")
    try:
        if not wikipedia_mode:
            ensure_index()
        if question:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"), st.spinner("Searching Wikipedia..." if wikipedia_mode else "Searching the documents..."):
                render_answer(question, wikipedia_mode)
    except errors.APIError as error:
        st.error(friendly_message(error))
    except WikipediaError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
