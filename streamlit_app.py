# Copyright 2025 Snowflake Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import textwrap

import streamlit as st

import llm
import rag

st.set_page_config(page_title="Document AI assistant", page_icon="✨")

rag.init_db()

HISTORY_LENGTH = 6

INSTRUCTIONS = textwrap.dedent("""
    - You are a helpful AI assistant that answers questions using the user's
      own documents.
    - Relevant excerpts from those documents are provided inside <context>
      tags, each labelled with its source.
    - Base your answer primarily on the provided context. If the context does
      not contain enough information, say so clearly instead of guessing.
    - Use markdown such as headers (starting with ##), code blocks, bullet
      points, and backticks for inline code.
    - Don't start the response with a markdown header.
    - Be brief, but clear.
    - When useful, mention which source a fact came from.
""")

SUGGESTIONS = {
    ":blue[:material/summarize:] Summarize my documents": (
        "Give me a high-level summary of the documents I've added."
    ),
    ":green[:material/search:] What topics are covered?": (
        "What are the main topics covered across my documents?"
    ),
    ":orange[:material/quiz:] Key facts": (
        "List the most important facts or findings from my documents."
    ),
}


def build_prompt(**kwargs):
    """Builds a prompt string with the kwargs as HTML-like tags."""
    parts = []
    for name, contents in kwargs.items():
        if contents:
            parts.append(f"<{name}>\n{contents}\n</{name}>")
    return "\n".join(parts)


def history_to_text(chat_history):
    return "\n".join(f"[{h['role']}]: {h['content']}" for h in chat_history)


def format_context(results):
    blocks = []
    for i, result in enumerate(results, 1):
        label = result["title"] or result["source_name"]
        blocks.append(
            f"[{i}] (source: {result['source_name']} — {label})\n"
            f"{result['content']}"
        )
    return "\n\n".join(blocks)


def build_question_prompt(question):
    """Retrieves relevant chunks and assembles the prompt."""
    recent_history = st.session_state.messages[-HISTORY_LENGTH:]
    recent_history_str = (
        history_to_text(recent_history) if recent_history else None
    )

    try:
        query_embedding = llm.embed_query(question)
    except Exception:
        # Fall back to keyword-only search if embeddings are unavailable.
        query_embedding = None

    results = rag.search(question, query_embedding)
    context = format_context(results) if results else None

    return build_prompt(
        context=context,
        recent_messages=recent_history_str,
        question=question,
    )


def get_response(prompt):
    return llm.stream_chat(st.session_state.provider, INSTRUCTIONS, prompt)


def show_feedback_controls(message_index):
    st.write("")
    with st.popover("How did I do?"):
        with st.form(key=f"feedback-{message_index}", border=False):
            with st.container(gap=None):
                st.markdown(":small[Rating]")
                st.feedback(options="stars")
            st.text_area("More information (optional)")
            if st.form_submit_button("Send feedback"):
                st.toast("Thanks for the feedback!")


@st.dialog("Legal disclaimer")
def show_disclaimer_dialog():
    st.caption("""
        This AI chatbot answers questions based on documents you provide and
        is powered by third-party LLM APIs. Answers may be inaccurate,
        incomplete, or biased. Any use or decisions based on such answers
        should include reasonable human oversight. Do not enter private,
        sensitive, or regulated data unless you are authorized to share it
        with the configured API providers.
    """)


# -----------------------------------------------------------------------------
# Sidebar: model provider selection.

with st.sidebar:
    st.header("Settings")

    providers = llm.available_providers()
    if not providers:
        st.error(
            "No API keys found. Add `ANTHROPIC_API_KEY` and/or "
            "`GEMINI_API_KEY` to `.streamlit/secrets.toml`."
        )
        st.session_state.provider = "Claude"
    else:
        st.session_state.provider = st.selectbox(
            "Chat model", providers, key="provider_choice"
        )

    if not llm.has_embeddings():
        st.warning(
            "`GEMINI_API_KEY` is missing. Ingestion and semantic search "
            "need it; chat will fall back to keyword-only search."
        )

    st.page_link(
        "pages/1_Manage_Documents.py",
        label="Manage documents",
        icon=":material/folder:",
    )


# -----------------------------------------------------------------------------
# Draw the UI.

st.html('<div style="font-size: 5rem; line-height: 1;">❉</div>')

title_row = st.container(horizontal=True, vertical_alignment="bottom")

with title_row:
    st.title("Document AI assistant", anchor=False, width="stretch")

total_chunks, _ = rag.stats()

user_just_asked_initial_question = (
    "initial_question" in st.session_state and st.session_state.initial_question
)
user_just_clicked_suggestion = (
    "selected_suggestion" in st.session_state
    and st.session_state.selected_suggestion
)
user_first_interaction = (
    user_just_asked_initial_question or user_just_clicked_suggestion
)
has_message_history = (
    "messages" in st.session_state and len(st.session_state.messages) > 0
)

# Show a different UI when the user hasn't asked a question yet.
if not user_first_interaction and not has_message_history:
    st.session_state.messages = []

    if total_chunks == 0:
        st.info(
            "No documents yet. Open **Manage documents** in the sidebar to "
            "add SQLite, CSV, Markdown, text, or PDF files."
        )

    with st.container():
        st.chat_input("Ask a question...", key="initial_question")

        st.pills(
            label="Examples",
            label_visibility="collapsed",
            options=SUGGESTIONS.keys(),
            key="selected_suggestion",
        )

    st.button(
        "&nbsp;:small[:gray[:material/balance: Legal disclaimer]]",
        type="tertiary",
        on_click=show_disclaimer_dialog,
    )

    st.stop()

# Show chat input at the bottom when a question has been asked.
user_message = st.chat_input("Ask a follow-up...")

if not user_message:
    if user_just_asked_initial_question:
        user_message = st.session_state.initial_question
    if user_just_clicked_suggestion:
        user_message = SUGGESTIONS[st.session_state.selected_suggestion]

with title_row:

    def clear_conversation():
        st.session_state.messages = []
        st.session_state.initial_question = None
        st.session_state.selected_suggestion = None

    st.button("Restart", icon=":material/refresh:", on_click=clear_conversation)

# Display chat messages from history as speech bubbles.
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.container()  # Fix ghost message bug.

        st.markdown(message["content"])

        if message["role"] == "assistant":
            show_feedback_controls(i)

if user_message:
    # Streamlit's Markdown engine interprets "$" as LaTeX code. Escape it.
    user_message = user_message.replace("$", r"\$")

    with st.chat_message("user"):
        st.text(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            full_prompt = build_question_prompt(user_message)

        with st.container():
            try:
                with st.spinner("Thinking..."):
                    response_gen = get_response(full_prompt)
                response = st.write_stream(response_gen)
            except Exception as error:
                response = (
                    f"Sorry, something went wrong while contacting the "
                    f"{st.session_state.provider} API:\n\n```\n{error}\n```"
                )
                st.error(response)

            st.session_state.messages.append(
                {"role": "user", "content": user_message}
            )
            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )

            show_feedback_controls(len(st.session_state.messages) - 1)
