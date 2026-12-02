# frontend/app.py
import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="ClaimGuard AI | Expense Verification",
    page_icon="🛡️",
    layout="wide",
)

if "token" not in st.session_state:
    st.session_state.token = None
if "user" not in st.session_state:
    st.session_state.user = None
if "backend_url" not in st.session_state:
    st.session_state.backend_url = BACKEND_URL


def login_user(username: str, password: str):
    resp = requests.post(
        f"{st.session_state.backend_url}/api/auth/login",
        data={"username": username, "password": password},
        timeout=10,
    )
    if resp.status_code == 200:
        data = resp.json()
        st.session_state.token = data["access_token"]
        st.session_state.user = data["user"]
        st.rerun()
    else:
        st.error(resp.json().get("detail", "Login failed"))


st.title("🛡️ ClaimGuard AI")
st.subheader("Multi-Model Intelligent Expense Verification & Policy Compliance System")


APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
IS_PRODUCTION = APP_ENV == "production"

with st.sidebar:
    st.markdown("### Backend Connection")

    if not IS_PRODUCTION:
        st.session_state.backend_url = st.text_input(
            "FastAPI URL",
            value=st.session_state.backend_url,
        )

    try:
        health = requests.get(
            f"{st.session_state.backend_url}/health",
            timeout=3,
        ).json()

        st.success(
            f"Online | Providers: "
            f"{', '.join(health.get('configured_providers', [])) or 'None yet'}"
        )
    except Exception:
        st.error("Backend offline — check the configured FastAPI URL")


    if st.session_state.user:
        u = st.session_state.user
        st.divider()
        st.markdown(f"**Signed in:** {u['full_name']}")
        st.caption(f"Role: `{u['role'].upper()}` | Dept: `{u['department']}`")
        if st.button("Logout", use_container_width=True):
            st.session_state.token = None
            st.session_state.user = None
            st.rerun()


if not st.session_state.token:
    st.markdown("#### Sign In")

    with st.form("login_form"):
        uname = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        submitted = st.form_submit_button(
            "Sign In",
            use_container_width=True,
        )

        if submitted:
            login_user(uname, pwd)

    if os.getenv("APP_ENV", "development").strip().lower() != "production":
        st.divider()
        st.markdown("#### Development Demo Accounts")
        st.info(
            "**Employee:** `employee1` / `pass123`\n\n"
            "**Manager:** `manager1` / `pass123`\n\n"
            "**Admin:** `admin1` / `pass123`"
        )

else:
    u = st.session_state.user
    st.success(f"Welcome back, **{u['full_name']}** (`{u['role'].upper()}`). Use the sidebar pages to navigate.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Active Role", u["role"].upper())
    c2.metric("Department", u["department"])
    c3.metric("Monthly Claim Quota", f"₹{u['monthly_claim_limit']:,.0f}")

    st.markdown(
        """
        ### End-to-End Verification Pipeline
        1. **Preprocessing & Security Guard:** Token estimation, long-context chunking, SHA-256 duplicate hash, and prompt-injection scanning.
        2. **Dynamic Model Routing:** Cost- and context-aware routing across Gemini, Groq (Llama 3.3), and OpenRouter (Mistral) with automatic fallback.
        3. **Structured Extraction & Validation:** Pydantic schema enforcement with bounded self-correction retries.
        4. **Independent Multi-Model Verification:** Cold audit by a second provider and field-level agreement scoring.
        5. **Deterministic Business Rules:** Hard policy limits, date windows, duplicate blocks, and RBAC enforcement before database commit.
        """
    )
    