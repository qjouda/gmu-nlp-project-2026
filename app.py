"""Streamlit interface for MasonRAG. Run `streamlit run app.py` in this folder."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_LLM_MODEL
from evaluation import load_threshold
from retrieval import MasonRAG

st.set_page_config(page_title="MasonRAG", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading retrieval indexes...")
def load_engine() -> MasonRAG:
    return MasonRAG()


st.title("🎓 MasonRAG")
st.caption(
    "Grounded answers from the official George Mason University catalog "
    "(courses, programs, and AP.1–AP.7 academic policies)."
)

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Retrieved passages", 3, 10, 5)
    threshold = st.number_input(
        "Abstention threshold",
        min_value=-1.0,
        max_value=1.0,
        value=float(load_threshold(default=0.0)),
        step=0.01,
        format="%.3f",
        help="The value saved by `python masonrag.py calibrate` (top-1 dense cosine on the development split).",
    )
    llm_model = st.text_input("Ollama model", value=DEFAULT_LLM_MODEL)
    st.info(
        "MasonRAG answers only from catalog evidence and abstains when the question is outside the indexed catalog."
    )

question = st.text_input(
    "Ask a catalog question",
    value="How many credits is AIT 626?",
    placeholder="Example: How many credits are required for the MS in AIT?",
)

if st.button("Ask MasonRAG", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        try:
            engine = load_engine()
            with st.spinner("Retrieving evidence and generating a grounded answer..."):
                result = engine.answer(
                    question,
                    top_k=top_k,
                    threshold=float(threshold),
                    llm_model=llm_model,
                )

            st.subheader("Answer")
            display_answer = result["answer"].split("\nSOURCE", 1)[0].strip()
            (st.warning if result["refused"] else st.success)(display_answer)

            confidence, gate, route = st.columns(3)
            confidence.metric("Dense confidence", f"{result['confidence']:.3f}")
            gate.metric("Threshold", f"{result['threshold']:.3f}")
            route.metric("Route", result["reason"])

            st.subheader("Sources")
            if result["refused"]:
                st.caption("No catalog page was cited because MasonRAG abstained.")
            elif result["sources"]:
                for source in result["sources"]:
                    st.markdown(f"- [{source['title']}]({source['url']})")
            else:
                st.write("No source page was returned.")

            with st.expander("Retrieved evidence and scores"):
                columns = [
                    "rank",
                    "rrf_score",
                    "bm25_rank",
                    "dense_rank",
                    "title",
                    "page_type",
                    "url",
                    "chunk_text",
                ]
                st.dataframe(
                    result["retrieved"][columns],
                    hide_index=True,
                    use_container_width=True,
                )
        except FileNotFoundError as error:
            st.error(
                f"A required project artifact is missing: {error}\n\nRun the setup commands in README.md first."
            )
        except Exception as error:
            st.error(str(error))
            st.caption(
                "If retrieval works but generation fails, start Ollama with `ollama serve` and pull the configured model."
            )

st.divider()
st.caption(
    "Academic prototype. Verify important decisions against the linked official catalog page; "
    "live schedules, account data, and real-time services are outside scope."
)
