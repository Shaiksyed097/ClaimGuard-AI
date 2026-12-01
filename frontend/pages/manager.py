# frontend/pages/2_Manager_Review_Queue.py
import requests
import streamlit as st

st.set_page_config(page_title="Manager Queue | ClaimGuard AI", page_icon="⚖️", layout="wide")

if not st.session_state.get("token"):
    st.warning("Please sign in first.")
    st.stop()

user = st.session_state.user
if user["role"] not in ("manager", "admin"):
    st.error("Access Denied: Only Managers and Admins can access the review queue.")
    st.stop()

BACKEND_URL = st.session_state.backend_url
HEADERS = {"Authorization": f"Bearer {st.session_state.token}"}

st.title("⚖️ Manager Human-in-the-Loop Review Queue")

resp = requests.get(f"{BACKEND_URL}/api/claims/", headers=HEADERS, timeout=15)
if resp.status_code != 200:
    st.error("Could not fetch claims.")
    st.stop()

claims = resp.json()
review_items = [c for c in claims if c["final_status"] in ("HUMAN_REVIEW", "NEEDS_CLARIFICATION")]

st.metric("Pending Escalated Claims", len(review_items))

if not review_items:
    st.info("No claims currently awaiting manager review.")
else:
    for item in review_items:
        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 1.5])
            c1.markdown(f"### `{item['claim_code']}` — {item.get('merchant_name') or 'Unknown Vendor'}")
            c1.write(f"**Status:** `{item['final_status']}` | **Category:** `{item.get('category')}`")
            c1.write(f"**Reason:** {item.get('decision_reason')}")

            c2.write(f"**Amount:** {item.get('claimed_amount')} {item.get('currency')}")
            c2.write(f"**Primary:** `{item.get('primary_model')}`")
            c2.write(f"**Verifier:** `{item.get('verifier_model')}` (Agreement: {item.get('agreement_score')})")
            if item.get("disagreement_notes"):
                c2.warning(f"Disagreements: {item['disagreement_notes']}")

            with c3:
                comment = st.text_input("Audit Note", value="Verified supporting receipt.", key=f"note_{item['id']}")
                b1, b2 = st.columns(2)
                if b1.button("Approve", key=f"app_{item['id']}", type="primary"):
                    r = requests.post(
                        f"{BACKEND_URL}/api/claims/{item['id']}/review",
                        json={"action": "APPROVED", "comment": comment},
                        headers=HEADERS,
                    )
                    if r.status_code == 200:
                        st.rerun()
                if b2.button("Reject", key=f"rej_{item['id']}"):
                    r = requests.post(
                        f"{BACKEND_URL}/api/claims/{item['id']}/review",
                        json={"action": "REJECTED", "comment": comment},
                        headers=HEADERS,
                    )
                    if r.status_code == 200:
                        st.rerun()

st.divider()
st.subheader("All Historical Claims")
st.dataframe(
    [
        {
            "Code": c["claim_code"],
            "Merchant": c["merchant_name"],
            "Date": c["expense_date"],
            "Category": c["category"],
            "Amount": c["claimed_amount"],
            "AI Rec": c["ai_recommendation"],
            "Agreement": c["agreement_score"],
            "Final Status": c["final_status"],
        }
        for c in claims
    ],
    use_container_width=True,
)