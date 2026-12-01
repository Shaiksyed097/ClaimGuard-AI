# frontend/pages/3_Admin_FinOps_Audit.py
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Admin FinOps & Audit | ClaimGuard AI", page_icon="📊", layout="wide")

if not st.session_state.get("token"):
    st.warning("Please sign in first.")
    st.stop()

user = st.session_state.user
if user["role"] != "admin":
    st.error("Access Denied: Admin role required (sign in as `admin1`).")
    st.stop()

BACKEND_URL = st.session_state.backend_url
HEADERS = {"Authorization": f"Bearer {st.session_state.token}"}

st.title("📊 Admin FinOps, Budget Controls & System Audit")

metrics = requests.get(f"{BACKEND_URL}/api/admin/metrics", headers=HEADERS, timeout=15).json()
spend = metrics["spend_summary"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Claims Processed", metrics["total_claims"])
c2.metric("Daily AI Spend", f"${spend['daily_spend_usd']:.5f}", f"Cap: ${spend['daily_budget_usd']:.2f}")
c3.metric("User AI Spend", f"${spend['user_spend_usd']:.5f}", f"Cap: ${spend['user_budget_usd']:.2f}")
c4.metric("Active AI Providers", len(metrics["configured_providers"]))

st.subheader("Runtime AI Budget Guardrails (Task 9 Control)")
with st.form("budget_form"):
    b1, b2 = st.columns(2)
    new_daily = b1.number_input("System Daily Budget (USD)", min_value=0.0, max_value=100.0, value=float(spend["daily_budget_usd"]), step=0.01, format="%.4f")
    new_user = b2.number_input("Per-User Daily Budget (USD)", min_value=0.0, max_value=50.0, value=float(spend["user_budget_usd"]), step=0.01, format="%.4f")
    if st.form_submit_button("Update AI Budget Limits"):
        r = requests.post(
            f"{BACKEND_URL}/api/admin/budget",
            json={"daily_budget_usd": new_daily, "user_budget_usd": new_user},
            headers=HEADERS,
        )
        if r.status_code == 200:
            st.success("Budget limits updated!")
            st.rerun()

st.subheader("Token & Cost Breakdown by Provider / Model")
if metrics["model_usage"]:
    st.dataframe(pd.DataFrame(metrics["model_usage"]), use_container_width=True)
else:
    st.info("No LLM token usage recorded yet.")

st.subheader("Immutable Pipeline Audit Logs")
logs = requests.get(f"{BACKEND_URL}/api/admin/audit-logs", headers=HEADERS, timeout=15).json()
if logs:
    st.dataframe(pd.DataFrame(logs), use_container_width=True)