"""CiteWise Streamlit UI: a chat assistant with streamed replies, plus cited answers from the PDFs or Wikipedia."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google.genai import errors

from chat import stream_words
from ingest import DATA_DIR
from rag import answer
from store import MAX_WAIT_SECONDS, RATE_LIMIT_CODE, build_index, get_client, get_collection, suggested_delay
from wiki import CONTACT_NAME, MAX_ARTICLE_CHARS, WikipediaError, answer_from_wikipedia

APP_NAME = "CiteWise"
KEY_NAME = "GEMINI_API_KEY"
MESSAGES = "messages"
PENDING = "pending_question"
CSS_PATH = Path(__file__).parent / "style.css"
CHAT = "Chat"
PDFS = "My PDFs"
WIKIPEDIA = "Wikipedia"
MODES = [CHAT, PDFS, WIKIPEDIA]
MODE_KEY = "mode"
BADGE = "Chat and cited answers"
SUBTITLE = "Chat freely, or ask your PDFs and Wikipedia for answers with a link to every source."
FEATURES = [
    ("Chat", "Talk with Gemini and ask follow-ups. No sources, so answers may be wrong or out of date."),
    ("My PDFs", "Answers drawn only from the PDFs listed in the sidebar, with page citations."),
    ("Wikipedia", "Searches Wikipedia live and answers only from the best-matching passages."),
]
NO_SOURCES_LABEL = "No sources, may be wrong or out of date"
CAPTIONS = {
    CHAT: f"Chat mode: the model answers from its own knowledge and remembers the last 10 messages. {NO_SOURCES_LABEL}.",
    PDFS: "My PDFs mode: answers come only from the PDFs listed in the sidebar, and each question is answered on its own.",
    WIKIPEDIA: (
        "Wikipedia mode: answers come only from the top Wikipedia articles found for your question, "
        "and each question is answered on its own. "
        f"Only the first part of each article (about {MAX_ARTICLE_CHARS:,} characters) is searched, "
        "so details later in a long article may be missed. Passages are picked by keyword match, "
        "so use words the article is likely to contain."
    ),
}
PLACEHOLDERS = {
    CHAT: "Message CiteWise",
    PDFS: "Ask a question about the documents",
    WIKIPEDIA: "Ask a question about Wikipedia",
}
SPINNERS = {PDFS: "Searching the documents...", WIKIPEDIA: "Searching Wikipedia..."}
WIKIPEDIA_CREDIT = (
    "Source: [Wikipedia](https://www.wikipedia.org/), text available under "
    "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). "
    "Follow each link to the article and its authors."
)
EXAMPLES = {
    CHAT: [
        "Explain how a vector database works",
        "Give me three tips for a job interview",
        "What is the difference between a list and a tuple in Python?",
    ],
    PDFS: [
        "What is RB-IOS, 2026?",
        "How can I track the status of a complaint?",
        "Can I withdraw my complaint at any stage?",
    ],
    WIKIPEDIA: [
        "What is artificial intelligence?",
        "Tell me about the Great Barrier Reef",
        "Who was Ada Lovelace?",
    ],
}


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
        if (suggested_delay(error) or 0) > MAX_WAIT_SECONDS:
            return "The Gemini API's free daily quota is used up. It resets daily, so please try again later."
        return "The Gemini API is rate limiting requests right now. Please wait a minute and try again."
    return "The Gemini API returned an error. Please try again in a moment."


def list_pdfs() -> list[str]:
    """Return the file names of the PDFs in data/, sorted."""
    return sorted(path.name for path in DATA_DIR.glob("*.pdf"))


def load_css() -> None:
    """Inject style.css, our own static file; this is the only stylesheet and no user, model or document text enters it."""
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero_html(chat_started: bool) -> str:
    """Build the hero from the fixed strings above only, so no user, model or document text can reach this HTML."""
    title = (
        '<div class="cw-title" role="heading" aria-level="1">Chat freely. '
        '<span class="cw-grad">Cite when it counts.</span></div>'
    )
    if chat_started:
        return f'<div class="cw-hero cw-compact">{title}</div>'
    cards = "".join(
        f'<div class="cw-card"><div class="cw-card-title">{name}</div><div class="cw-card-text">{text}</div></div>'
        for name, text in FEATURES
    )
    return (
        f'<div class="cw-hero"><span class="cw-badge">{BADGE}</span>{title}<p class="cw-sub">{SUBTITLE}</p></div>'
        f'<div class="cw-cards">{cards}</div>'
    )


def new_chat() -> None:
    """Start a new chat by forgetting the whole conversation."""
    st.session_state[MESSAGES] = []


def queue_question(question: str) -> None:
    """Remember an example question so the next run answers it."""
    st.session_state[PENDING] = question


def render_sidebar() -> None:
    """Draw the sidebar: the app name and the PDFs that My PDFs mode answers from."""
    with st.sidebar:
        st.header(APP_NAME)
        st.subheader("Loaded PDFs")
        pdfs = list_pdfs()
        st.markdown("\n".join(f"- {name}" for name in pdfs) if pdfs else "No PDFs found in `data/`.")


def render_controls() -> str:
    """Draw the mode selector and the New chat button side by side, and return the chosen mode."""
    selector, reset = st.columns([4, 1], vertical_alignment="center")
    mode = selector.radio("Mode", MODES, key=MODE_KEY, horizontal=True, label_visibility="collapsed")
    reset.button("New chat", on_click=new_chat, disabled=not st.session_state[MESSAGES], width="stretch")
    return mode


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


def render_notes(reply: dict) -> None:
    """Draw what goes under an assistant reply: the no-sources label in Chat, else the Wikipedia credit and source cards."""
    if reply["mode"] == CHAT:
        st.caption(NO_SOURCES_LABEL)
    elif reply["sources"]:
        if reply["mode"] == WIKIPEDIA:
            st.caption(WIKIPEDIA_CREDIT)
        show_sources(reply["sources"], reply["mode"] == WIKIPEDIA)


def render_reply(reply: dict) -> None:
    """Draw an assistant reply: its text, then its notes."""
    st.write(reply["content"])
    render_notes(reply)


def render_history() -> None:
    """Redraw every earlier message of the conversation."""
    for message in st.session_state[MESSAGES]:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])
            else:
                render_reply(message)


def show_examples(mode: str) -> None:
    """Offer one button per example question for the current mode."""
    st.markdown('<div class="cw-label">Try an example</div>', unsafe_allow_html=True)
    examples = EXAMPLES[mode]
    for column, example in zip(st.columns(len(examples)), examples):
        column.button(example, on_click=queue_question, args=(example,), width="stretch")


def stream_chat_reply(question: str) -> dict:
    """Stream the Chat answer word by word into the open message and return it as an assistant message."""
    text = st.write_stream(stream_words(st.session_state[MESSAGES], question))
    reply = {"role": "assistant", "content": text, "sources": [], "mode": CHAT}
    render_notes(reply)
    return reply


def build_reply(question: str, mode: str) -> dict:
    """Answer `question` from Wikipedia or the PDFs (building the index first if needed) as an assistant message."""
    if mode == WIKIPEDIA:
        text, sources = answer_from_wikipedia(question)
    else:
        ensure_index()
        text, sources = answer(question)
    return {"role": "assistant", "content": text, "sources": sources, "mode": mode}


def answer_question(question: str, mode: str) -> None:
    """Show the question and its answer (streamed in Chat, after a spinner otherwise), then add both to the conversation."""
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            if mode == CHAT:
                reply = stream_chat_reply(question)
            else:
                with st.spinner(SPINNERS[mode]):
                    reply = build_reply(question, mode)
                render_reply(reply)
        except errors.APIError as error:
            st.error(friendly_message(error))
            return
        except (WikipediaError, ValueError) as error:
            st.error(str(error))
            return
    st.session_state[MESSAGES] += [{"role": "user", "content": question}, reply]


def next_question(mode: str) -> str | None:
    """Return the clicked example question or the typed one, whichever was submitted this run."""
    typed = st.chat_input(PLACEHOLDERS[mode])
    return st.session_state.pop(PENDING, None) or typed


def settings_ok(mode: str) -> bool:
    """Check the required settings, showing an error for the first one that is missing."""
    if not load_setting(KEY_NAME):
        st.error(f"{KEY_NAME} is not set. Add it to .env locally, or to the app's secrets on Streamlit Cloud.")
        return False
    if mode == WIKIPEDIA and not load_setting(CONTACT_NAME):
        st.error(
            f"{CONTACT_NAME} is not set. Wikipedia requires a contact (an email or URL) in the User-Agent. "
            "Add it to .env locally, or to the app's secrets on Streamlit Cloud."
        )
        return False
    return True


def main() -> None:
    """Render the page and answer the submitted message; no Gemini call happens until one is sent."""
    st.set_page_config(page_title=APP_NAME)
    load_css()
    st.session_state.setdefault(MESSAGES, [])
    render_sidebar()
    hero = st.empty()
    mode = render_controls()
    ready = settings_ok(mode)
    question = next_question(mode) if ready else None
    with hero.container():
        st.markdown(hero_html(bool(st.session_state[MESSAGES] or question)), unsafe_allow_html=True)
    if not ready:
        st.stop()

    st.caption(CAPTIONS[mode])
    render_history()
    if question:
        answer_question(question, mode)
    if not st.session_state[MESSAGES]:
        show_examples(mode)


if __name__ == "__main__":
    main()
