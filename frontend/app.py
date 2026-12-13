import os
from pathlib import Path
import requests
import streamlit as st
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

API_BASE = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="DMH Clinical Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    html, body, .stApp, [class*="css"], [class*="st-"], input, textarea, button, label, p, div, span {
        font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', Consolas, monospace !important;
    }

    .stApp {
        background-color: #070b12 !important;
        color: #e6edf7 !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #0b111b !important;
        border-right: 1px solid #1b273b !important;
    }

    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {
        color: #e6edf7 !important;
    }

    section[data-testid="stSidebar"] input,
    .stTextArea textarea,
    .stTextInput input {
        background-color: #0f1624 !important;
        color: #f8fafc !important;
        border: 1px solid #24344d !important;
        border-radius: 6px !important;
        font-size: 0.9rem !important;
    }

    div[data-testid="stAlert"] {
        background-color: #2a1215 !important;
        border: 1px solid #991b1b !important;
        border-radius: 8px !important;
    }
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div {
        color: #fecaca !important;
    }

    .dmh-card {
        background-color: #0d1421;
        border: 1px solid #1d2b42;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 12px;
        margin-bottom: 14px;
    }

    .dmh-label {
        font-size: 0.72rem !important;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #7dd3fc !important;
        margin-bottom: 8px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "active_mrn" not in st.session_state:
    st.session_state.active_mrn = "MRN010"
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Patient Query"
if "last_query_result" not in st.session_state:
    st.session_state.last_query_result = None
if "last_med_result" not in st.session_state:
    st.session_state.last_med_result = None


def check_api_health() -> bool:
    try:
        r = requests.get(f"{API_BASE}/", timeout=2)
        return r.status_code < 500
    except requests.RequestException:
        return False


def ask_backend(mrn: str, question: str):
    try:
        r = requests.post(
            f"{API_BASE}/api/query",
            json={"mrn": mrn, "question": question},
            timeout=180,
        )
        if not r.ok:
            return None, f"HTTP {r.status_code}: {r.text}"
        return r.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def render_answer_box(result_state, title: str = "CLINICAL ANSWER"):
    if not result_state:
        return
    st.markdown('<div class="dmh-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="dmh-label">{title}</div>', unsafe_allow_html=True)
    if result_state["error"]:
        st.error(result_state["error"])
    else:
        payload = result_state["data"] or {}
        st.markdown(payload.get("answer", "No answer returned."))
        sources = payload.get("sources") or []
        if sources:
            st.caption("Sources: " + ", ".join(str(s) for s in sources))
    st.markdown("</div>", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("### DMH")
    st.caption("CLINICAL INTELLIGENCE")

    if check_api_health():
        st.markdown("🟢 **API Connected**")
    else:
        st.markdown("🔴 **API Disconnected**")
    st.caption(API_BASE.replace("http://", "").replace("https://", ""))

    st.divider()
    st.markdown('<div class="dmh-label">NAVIGATION</div>', unsafe_allow_html=True)

    pages = ["Patient Query", "Time Summary", "Medication Safety", "Upload Records"]
    choice = st.radio(
        "nav",
        pages,
        index=pages.index(st.session_state.nav_page),
        label_visibility="collapsed",
    )
    st.session_state.nav_page = choice

    st.divider()
    st.markdown('<div class="dmh-label">ACTIVE PATIENT</div>', unsafe_allow_html=True)
    mrn_input = st.text_input("MRN", value=st.session_state.active_mrn, label_visibility="collapsed")
    if mrn_input.strip():
        st.session_state.active_mrn = mrn_input.strip().upper()
    st.caption(f"MRN: {st.session_state.active_mrn}")


page = st.session_state.nav_page
mrn = st.session_state.active_mrn

if page == "Patient Query":
    st.markdown('<div class="dmh-label">NATURAL LANGUAGE QUERY</div>', unsafe_allow_html=True)
    st.markdown('<div class="dmh-label">CLINICAL QUESTION</div>', unsafe_allow_html=True)
    question = st.text_area(
        "Clinical question",
        key="clinical_question_input",
        placeholder="What was the course in the hospital ?",
        height=95,
        label_visibility="collapsed",
    )

    col_run, col_clear, _ = st.columns([1.4, 1, 5])
    with col_run:
        run_clicked = st.button("Run Query", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Clear", use_container_width=True):
            st.session_state.last_query_result = None
            st.rerun()

    if run_clicked and question.strip():
        with st.spinner("Searching AstraDB & querying model..."):
            data, err = ask_backend(mrn, question.strip())
            st.session_state.last_query_result = {"error": err, "data": data}

    render_answer_box(st.session_state.last_query_result)

elif page == "Medication Safety":
    st.markdown("### Medication Safety")
    st.caption(f"Reviewing hospitalisation and discharge medications for {mrn}")

    med_prompt = st.text_input(
        "Medication focus",
        value="List all medications during hospitalisation and discharge medications with exact names, dosages, frequencies, and durations.",
    )
    if st.button("Check Medications", type="primary"):
        with st.spinner("Retrieving medication sections..."):
            data, err = ask_backend(mrn, med_prompt.strip())
            st.session_state.last_med_result = {"error": err, "data": data}

    render_answer_box(st.session_state.last_med_result, title="MEDICATION SUMMARY")

elif page == "Time Summary":
    st.markdown("### Time Summary")
    st.caption(f"Timeline & stay summary for {mrn}")
    if st.button("Generate Time Summary", type="primary"):
        with st.spinner("Building clinical timeline..."):
            data, err = ask_backend(
                mrn,
                "Summarize the admission, clinical course in the hospital, discharge status, and follow-up timeline.",
            )
            st.session_state.last_query_result = {"error": err, "data": data}

    render_answer_box(st.session_state.last_query_result, title="TIME SUMMARY")

elif page == "Upload Records":
    st.markdown("### Upload Records")
    uploaded_file = st.file_uploader("Upload Clinical PDF", type=["pdf"])
    mrn_override = st.text_input("Optional MRN Override (leave blank to auto-detect from PDF)")

    if st.button("Upload & Index", type="primary") and uploaded_file is not None:
        with st.spinner("Uploading & indexing clinical record..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            data_form = {"mrn": mrn_override.strip()} if mrn_override.strip() else {}
            try:
                r = requests.post(f"{API_BASE}/api/upload", files=files, data=data_form, timeout=300)
                if not r.ok:
                    st.error(f"Upload failed: HTTP {r.status_code}: {r.text}")
                else:
                    resp = r.json()
                    if resp.get("mrn"):
                        st.session_state.active_mrn = str(resp["mrn"]).upper()
                    st.success(f"Indexed into AstraDB — MRN: {st.session_state.active_mrn}")
                    st.json(resp)
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")