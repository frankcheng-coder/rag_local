"""Streamlit UI for the Regulatory Finance Document Assistant."""

import streamlit as st

from rag_chain import answer_question


st.set_page_config(
    page_title="Regulatory Finance Document Assistant",
    layout="wide",
)

st.title("Regulatory Finance Document Assistant")
st.caption("Ask questions over local PDF and Markdown documents in the data folder.")

with st.sidebar:
    st.header("Setup")
    st.markdown(
        "1. Add PDF or Markdown files to `data/`.\n"
        "2. Set `OPENAI_API_KEY` in your environment or `.env` file.\n"
        "3. Run `python ingest.py`.\n"
        "4. Start this app with `streamlit run app.py`."
    )

question = st.text_area(
    "Question",
    placeholder="What does the guidance say about liquidity risk management?",
    height=120,
)

ask_clicked = st.button("Ask", type="primary", disabled=not question.strip())

if ask_clicked:
    with st.spinner("Retrieving document context and generating an answer..."):
        try:
            # The chain returns both the final answer and the exact chunks retrieved.
            result = answer_question(question.strip())
        except Exception as exc:
            st.error(str(exc))
        else:
            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Retrieved source chunks")
            for index, source in enumerate(result["sources"], start=1):
                title = f"{index}. {source['source']} | {source['chunk_id']}"
                with st.expander(title, expanded=index == 1):
                    st.write(source["content"])
