"""
app.py
-------
EDAgent — Streamlit app for the autonomous EDA agent.

Upload any CSV (or use the bundled sample messy dataset), let the agent
run an autonomous exploration pass, then ask follow-up questions. The
tool-call trace is shown so you can see exactly which operations the
agent chose to run and in what order — this is the point of the demo:
visible agentic reasoning, not a black box.

Run locally:
    streamlit run app.py

Deploy:
    Push to GitHub -> Streamlit Community Cloud -> add GROQ_API_KEY as a
    secret.
"""

import base64
import os
import sys

import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from eda_session import EDASession  # noqa: E402
from tools import build_tools  # noqa: E402
from agent import build_agent_executor, run_agent  # noqa: E402

st.set_page_config(page_title="EDAgent — Autonomous Data Exploration", page_icon="🔎", layout="centered")

AUTOPILOT_PROMPT = (
    "Explore this dataset autonomously. Profile it, investigate and clean any data "
    "quality issues you find, generate visualizations for the most interesting "
    "numeric columns, check correlations, and give me a clear summary of what you "
    "found and what you did."
)


def get_api_key():
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.environ.get("GROQ_API_KEY", "")


def render_chart(chart: dict):
    img_bytes = base64.b64decode(chart["image_base64"])
    st.image(img_bytes, caption=chart["title"])


def render_tool_trace(trace: list):
    if not trace:
        return
    with st.expander(f"🔧 Agent tool calls ({len(trace)} steps)", expanded=False):
        for i, step in enumerate(trace, 1):
            st.markdown(f"**Step {i}: `{step['tool']}`**")
            st.code(str(step["input"]), language="python")
            st.text(step["output"][:500] + ("..." if len(step["output"]) > 500 else ""))
            st.divider()


def main():
    st.title("🔎 EDAgent")
    st.caption(
        "An autonomous agent that profiles, cleans, and visualizes any CSV — it "
        "decides which operation to run next based on what it finds, not a fixed "
        "pipeline."
    )

    api_key = get_api_key()
    if not api_key:
        st.warning(
            "No Groq API key found. Add `GROQ_API_KEY` to `.streamlit/secrets.toml` "
            "locally, or as a secret in Streamlit Community Cloud."
        )
        st.stop()

    if "session" not in st.session_state:
        st.session_state.session = EDASession()
        st.session_state.data_loaded = False
        st.session_state.messages = []

    with st.sidebar:
        st.subheader("About this project")
        st.markdown(
            "**EDAgent** uses tool-calling (not free-form code generation) so every "
            "operation is a tested, reliable function — the agent decides *which* "
            "tool to call and *when*, based on what it discovers at each step."
        )
        st.subheader("How it works")
        st.markdown(
            "1. Load a dataset (upload or use the sample)\n"
            "2. Click **Run autonomous exploration**\n"
            "3. Watch the agent profile, clean, and visualize it step by step\n"
            "4. Ask follow-up questions in the chat"
        )
        if st.button("Reset session"):
            st.session_state.session = EDASession()
            st.session_state.data_loaded = False
            st.session_state.messages = []
            st.rerun()

    st.subheader("1. Load a dataset")
    col1, col2 = st.columns(2)
    with col1:
        uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    with col2:
        st.markdown("Or:")
        use_sample = st.button("Use bundled sample dataset (messy sales data)")

    if uploaded is not None and not st.session_state.data_loaded:
        df = pd.read_csv(uploaded)
        summary = st.session_state.session.load_dataframe(df, source_name=uploaded.name)
        st.session_state.data_loaded = True
        st.success(f"Loaded {uploaded.name}")
        st.text(summary)

    if use_sample and not st.session_state.data_loaded:
        if not os.path.exists("data/sample_messy_sales.csv"):
            st.error("Sample dataset not found. Run `python data/generate_sample_data.py` first.")
            st.stop()
        summary = st.session_state.session.load_csv("data/sample_messy_sales.csv")
        st.session_state.data_loaded = True
        st.success("Loaded bundled sample dataset (deliberately messy, for demo purposes)")
        st.text(summary)

    if not st.session_state.data_loaded:
        st.info("Upload a CSV or use the sample dataset to get started.")
        st.stop()

    st.dataframe(st.session_state.session.df.head(10), use_container_width=True)

    tools = build_tools(st.session_state.session)
    executor = build_agent_executor(tools, api_key)

    st.subheader("2. Let the agent explore")
    if st.button("🚀 Run autonomous exploration", type="primary"):
        with st.spinner("Agent is profiling, cleaning, and visualizing the dataset..."):
            output_text, trace = run_agent(executor, AUTOPILOT_PROMPT)

        st.session_state.messages.append({
            "role": "assistant", "content": output_text, "trace": trace,
            "charts": list(st.session_state.session.charts),
        })
        st.session_state.session.charts = []  # cleared after attaching to this message

    st.subheader("3. Findings & follow-up questions")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                render_tool_trace(msg["trace"])
            if msg.get("charts"):
                for chart in msg["charts"]:
                    render_chart(chart)

    question = st.chat_input("Ask a follow-up question, e.g. 'show me a boxplot of price by category'")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        chat_history = []
        for m in st.session_state.messages[:-1]:
            role = "user" if m["role"] == "user" else "assistant"
            chat_history.append((role, m["content"]))

        with st.chat_message("assistant"):
            with st.spinner("Agent is working..."):
                output_text, trace = run_agent(executor, question)
                new_charts = list(st.session_state.session.charts)
                st.session_state.session.charts = []

            st.markdown(output_text)
            render_tool_trace(trace)
            for chart in new_charts:
                render_chart(chart)

        st.session_state.messages.append({
            "role": "assistant", "content": output_text, "trace": trace, "charts": new_charts,
        })


if __name__ == "__main__":
    main()
