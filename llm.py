"""LLM and embedding clients.

Chat can use Claude or Gemini (selectable in the UI). Embeddings always use
Gemini's embedding API, so GEMINI_API_KEY is required for ingestion and for
the vector half of hybrid search.

API keys are read from Streamlit secrets (.streamlit/secrets.toml):

    ANTHROPIC_API_KEY = "sk-ant-..."
    GEMINI_API_KEY    = "..."
"""

import math

import streamlit as st

CLAUDE_MODEL = "claude-sonnet-4-6"
GEMINI_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
MAX_OUTPUT_TOKENS = 2048
_EMBED_BATCH = 100


def get_secret(name):
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return None


def available_providers():
    """Chat providers that have an API key configured."""
    providers = []
    if get_secret("ANTHROPIC_API_KEY"):
        providers.append("Claude")
    if get_secret("GEMINI_API_KEY"):
        providers.append("Gemini")
    return providers


def has_embeddings():
    return get_secret("GEMINI_API_KEY") is not None


@st.cache_resource
def _anthropic_client():
    from anthropic import Anthropic

    return Anthropic(api_key=get_secret("ANTHROPIC_API_KEY"))


@st.cache_resource
def _genai_client():
    from google import genai

    return genai.Client(api_key=get_secret("GEMINI_API_KEY"))


def stream_chat(provider, system, user_prompt):
    """Yields response text chunks from the selected provider."""
    if provider == "Claude":
        client = _anthropic_client()
        with client.messages.stream(
            model=CLAUDE_MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            yield from stream.text_stream
    else:
        from google.genai import types

        client = _genai_client()
        stream = client.models.generate_content_stream(
            model=GEMINI_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            ),
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text


def _normalize(vector):
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def _embed(texts, task_type):
    from google.genai import types

    if not has_embeddings():
        raise RuntimeError(
            "GEMINI_API_KEY is required for embeddings. "
            "Add it to .streamlit/secrets.toml."
        )
    client = _genai_client()
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    return [_normalize(list(e.values)) for e in response.embeddings]


def embed_query(text):
    return _embed([text], "RETRIEVAL_QUERY")[0]


def embed_documents(texts, on_progress=None):
    """Embeds many texts in batches. `on_progress(done, total)` is optional."""
    out = []
    for i in range(0, len(texts), _EMBED_BATCH):
        out.extend(_embed(texts[i : i + _EMBED_BATCH], "RETRIEVAL_DOCUMENT"))
        if on_progress:
            on_progress(min(i + _EMBED_BATCH, len(texts)), len(texts))
    return out
