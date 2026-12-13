# CiteWise

A chat assistant (Chat mode, no sources) that also answers questions, with citations, from the PDFs in `data/` (My PDFs mode) or from live Wikipedia articles (Wikipedia mode). (The repository folder and the internal Chroma collection are still named `docqa`; renaming the collection would force an index rebuild.)

## Stack

- Python 3.13, virtualenv in `.venv/`
- `pypdf` for PDF text extraction
- `chromadb` for the vector store (persisted in `chroma_db/`, git-ignored)
- `google-genai` for embeddings and answer generation (generation model `gemini-3.5-flash-lite`, set once as `GENERATION_MODEL` in `rag.py` and used by Chat, My PDFs mode, Wikipedia mode and query rewriting)
- `streamlit` for the UI
- **No LangChain** (or LlamaIndex or similar frameworks). Call the libraries above directly.

## Secrets

- Read `GEMINI_API_KEY` from `.env` (via `python-dotenv`) or from Streamlit secrets (`st.secrets`, `.streamlit/secrets.toml`).
- **Never print, log, echo, or display the key.** That covers `print`, logging, Streamlit widgets, error messages, and tracebacks.
- Never read `.env` aloud or paste its contents into chat, commits, or docs.
- `.env`, `.streamlit/secrets.toml`, and `.venv/` are git-ignored. Keep them that way.

## Layout

- `data/`: source PDFs
- `chroma_db/`: persisted vector index (generated)
- `requirements.txt`: dependencies
- `style.css`: the app's visual style, injected by `app.py`; `.streamlit/config.toml` holds the theme colours
- Never put user, model or document text into HTML rendered with `unsafe_allow_html`; only fixed strings and `style.css` go there.

Add new modules as flat files in the project root until the app needs more structure.

## Code style

- Keep functions small and single-purpose.
- Type hints on all function parameters and return values.
- A short docstring (one or two lines) on every function.
- No dead code, speculative abstractions, or unused dependencies.

## Commands

```powershell
.venv\Scripts\Activate.ps1          # activate the venv
pip install -r requirements.txt     # install dependencies
streamlit run app.py                # run the app (once app.py exists)
```

## Working with Claude

- After writing each file, explain to the user what it does.
- Do only what was asked. Do not build extra features ahead of the request.
