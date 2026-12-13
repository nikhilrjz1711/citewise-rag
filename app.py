"""CiteWise Streamlit UI: chat with cited answers from the PDFs or Wikipedia, with source cards and history."""

import os

import streamlit as st
from dotenv import load_dotenv
from google.genai import errors

from ingest import DATA_DIR
from rag import answer
from store import RATE_LIMIT_CODE, build_index, get_client, get_collection
from wiki import CONTACT_NAME, MAX_ARTICLE_CHARS, WikipediaError, answer_from_wikipedia

APP_NAME = "CiteWise"
KEY_NAME = "GEMINI_API_KEY"
MESSAGES = "messages"
PENDING = "pending_question"
TAGLINE = "Ask a question and get an answer that cites its sources, grounded only in your PDFs or in Wikipedia."
PDF_CAPTION = "PDF mode: answers come only from the PDFs listed in the sidebar."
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
PDF_EXAMPLES = [
    "What is RB-IOS, 2026?",
    "How can I track the status of a complaint?",
    "Can I withdraw my complaint at any stage?",
]
WIKIPEDIA_EXAMPLES = [
    "What is artificial intelligence?",
    "Tell me about the Great Barrier Reef",
    "Who was Ada Lovelace?",
]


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


def list_pdfs() -> list[str]:
    """Return the file names of the PDFs in data/, sorted."""
    return sorted(path.name for path in DATA_DIR.glob("*.pdf"))


def clear_chat() -> None:
    """Forget the whole conversation."""
    st.session_state[MESSAGES] = []


def queue_question(question: str) -> None:
    """Remember an example question so the next run answers it."""
    st.session_state[PENDING] = question


def render_sidebar() -> bool:
    """Draw the sidebar (mode switch, loaded PDFs, clear button) and return whether Wikipedia mode is on."""
    with st.sidebar:
        st.header(APP_NAME)
        wikipedia_mode = st.toggle("Wikipedia mode", help="Answer from live Wikipedia articles instead of the PDFs.")
        st.subheader("Loaded PDFs")
        pdfs = list_pdfs()
        st.markdown("\n".join(f"- {name}" for name in pdfs) if pdfs else "No PDFs found in `data/`.")
        st.button("Clear chat", on_click=clear_chat, disabled=not st.session_state[MESSAGES])
    return wikipedia_mode


def show_source_card(heading: str, text: str) -> None:
    """Draw one source as a bordered card: a bold heading and the excerpt."""
    with st.container(border=True):
        st.markdown(f"**{heading}**")
        st.text(text)


def show_sources(sources: list[dict], wikipedia: bool) -> None:
    """Show the retrieved excerpts as cards inside an expandable section."""
    with st.expander(f"Sources ({len(sources)})"):
        for rank, source in enumerate(sources, start=1):
            if wikipedia:
                heading = f"#{rank} · [{source['title']}]({source['url']})"
            else:
                heading = f"#{rank} · {source['file']} · page {source['page']}"
            show_source_card(heading, source["text"])


def render_reply(reply: dict) -> None:
    """Draw an assistant reply: its text, then the Wikipedia credit (if any) and its source cards."""
    st.write(reply["content"])
    if reply["sources"]:
        if reply["wikipedia"]:
            st.caption(WIKIPEDIA_CREDIT)
        show_sources(reply["sources"], reply["wikipedia"])


def render_history() -> None:
    """Redraw every earlier message of the conversation."""
    for message in st.session_state[MESSAGES]:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])
            else:
                render_reply(message)


def show_examples(wikipedia_mode: bool) -> None:
    """Offer one button per example question for the current mode."""
    st.markdown("Try an example:")
    for example in WIKIPEDIA_EXAMPLES if wikipedia_mode else PDF_EXAMPLES:
        st.button(example, on_click=queue_question, args=(example,))


def build_reply(question: str, wikipedia_mode: bool) -> dict:
    """Answer `question` from Wikipedia or the PDFs (building the index first if needed) as an assistant message."""
    if wikipedia_mode:
        text, sources = answer_from_wikipedia(question)
    else:
        ensure_index()
        text, sources = answer(question)
    return {"role": "assistant", "content": text, "sources": sources, "wikipedia": wikipedia_mode}


def answer_question(question: str, wikipedia_mode: bool) -> None:
    """Show the question and its answer with a spinner, then add both to the conversation; on failure show the error instead."""
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching Wikipedia..." if wikipedia_mode else "Searching the documents..."):
                reply = build_reply(question, wikipedia_mode)
        except errors.APIError as error:
            st.error(friendly_message(error))
            return
        except WikipediaError as error:
            st.error(str(error))
            return
        render_reply(reply)
    st.session_state[MESSAGES] += [{"role": "user", "content": question}, reply]


def next_question(wikipedia_mode: bool) -> str | None:
    """Return the clicked example question or the typed one, whichever was submitted this run."""
    typed = st.chat_input("Ask a question about Wikipedia" if wikipedia_mode else "Ask a question about the documents")
    return st.session_state.pop(PENDING, None) or typed


def settings_ok(wikipedia_mode: bool) -> bool:
    """Check the required settings, showing an error for the first one that is missing."""
    if not load_setting(KEY_NAME):
        st.error(f"{KEY_NAME} is not set. Add it to .env locally, or to the app's secrets on Streamlit Cloud.")
        return False
    if wikipedia_mode and not load_setting(CONTACT_NAME):
        st.error(
            f"{CONTACT_NAME} is not set. Wikipedia requires a contact (an email or URL) in the User-Agent. "
            "Add it to .env locally, or to the app's secrets on Streamlit Cloud."
        )
        return False
    return True


def main() -> None:
    """Render the page and answer the submitted question; no Gemini call happens until a question is asked."""
    st.set_page_config(page_title=APP_NAME)
    st.session_state.setdefault(MESSAGES, [])
    wikipedia_mode = render_sidebar()
    st.title(APP_NAME)
    st.write(TAGLINE)
    st.caption(WIKIPEDIA_CAPTION if wikipedia_mode else PDF_CAPTION)
    if not settings_ok(wikipedia_mode):
        st.stop()

    render_history()
    question = next_question(wikipedia_mode)
    if question:
        answer_question(question, wikipedia_mode)
    if not st.session_state[MESSAGES]:
        show_examples(wikipedia_mode)


if __name__ == "__main__":
    main()
