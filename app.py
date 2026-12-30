"""Streamlit front end for the Nemotron data analyst agent."""
import hmac
import io

import pandas as pd
import streamlit as st
from openai import OpenAI

from agent import run_agent

MAX_STEPS = 6            # code runs per question
TIME_LIMIT = 60          # seconds per code run
MAX_RUNS_PER_SESSION = 10  # questions per visitor session, to protect the API key
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

st.set_page_config(page_title="Nemotron Data Analyst", page_icon="📊", layout="wide")


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:  # no secrets file at all
        return default


# ---------- Password gate: the app runs model-written code, so it must not be open to everyone ----------
def require_password():
    expected = secret("APP_PASSWORD")
    if not expected:
        st.error("APP_PASSWORD is not set in the app's secrets.")
        st.stop()
    if st.session_state.get("authenticated"):
        return
    st.title("📊 Nemotron Data Analyst")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state.authenticated = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


require_password()

if not secret("NVIDIA_API_KEY"):
    st.error("NVIDIA_API_KEY is not set in the app's secrets.")
    st.stop()
client = OpenAI(base_url=secret("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                api_key=secret("NVIDIA_API_KEY"))
model = secret("MODEL", DEFAULT_MODEL)


# ---------- Sidebar: data and settings ----------
@st.cache_data
def load_sample():
    import seaborn as sns
    return sns.load_dataset("penguins")


with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Sample (penguins)", "Upload CSV"])
    if source == "Upload CSV":
        upload = st.file_uploader("CSV file", type="csv")
        if upload is None:
            st.info("Upload a CSV to continue.")
            st.stop()
        df, data_name = pd.read_csv(io.BytesIO(upload.getvalue())), upload.name
    else:
        df, data_name = load_sample(), "penguins (sample)"

    st.header("Settings")
    thinking = st.toggle("Deep thinking (slower)", value=False)
    runs_used = st.session_state.get("runs_used", 0)
    st.caption(f"Model: {model}")
    st.caption(f"Questions used: {runs_used} / {MAX_RUNS_PER_SESSION}")


# ---------- Main page ----------
st.title("📊 Nemotron Data Analyst")
st.caption("Ask a question about your data. The agent writes Python, runs it, fixes its own errors, "
           "and ends with charts and a report.")

with st.expander(f"Preview: {data_name} ({df.shape[0]} rows x {df.shape[1]} columns)"):
    st.dataframe(df.head(20))

question = st.text_area("Your question (English works best)",
                        "Which penguin species is heaviest, and does body mass differ between males and females?")
run_clicked = st.button("Run agent", type="primary",
                        disabled=runs_used >= MAX_RUNS_PER_SESSION or not question.strip())


def show_step(event):
    plan = event["plan"].strip()
    title = f"Step {event['step']}" + (f": {plan[:80]}" if plan else "")
    icon = "❌" if event["result"].startswith("ERROR") else "✅"
    with st.expander(f"{icon} {title}"):
        st.code(event["code"], language="python")
        st.text(event["result"])
        for png in event["charts"]:
            st.image(png)


def show_results(steps, report):
    charts = [png for e in steps for png in e["charts"]]
    if charts:
        st.subheader("Charts")
        for png in charts:
            st.image(png)
    st.subheader("Report")
    st.markdown(report)


if run_clicked:
    st.session_state.runs_used = runs_used + 1
    steps, report = [], None
    with st.status("Agent is working...", expanded=True) as status:
        try:
            for event in run_agent(client, model, df, question, data_name,
                                   max_steps=MAX_STEPS, thinking=thinking, time_limit=TIME_LIMIT):
                if event["type"] == "step":
                    steps.append(event)
                    show_step(event)
                elif event["type"] == "info":
                    st.info(event["text"])
                else:
                    report = event["text"]
            status.update(label=f"Done in {len(steps)} step(s)", state="complete", expanded=False)
        except Exception as e:
            status.update(label="The agent stopped with an error", state="error")
            st.error(f"{type(e).__name__}: {str(e)[:300]}")
    if report:
        st.session_state.last = {"steps": steps, "report": report}
        show_results(steps, report)

elif "last" in st.session_state:
    last = st.session_state.last
    with st.expander(f"Steps of the last run ({len(last['steps'])})"):
        for event in last["steps"]:
            show_step(event)
    show_results(last["steps"], last["report"])
