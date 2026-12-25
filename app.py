import json, pathlib
import streamlit as st, joblib
import core

ROOT = pathlib.Path(__file__).parent
st.set_page_config(page_title="OfferShield", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_model():
    p = ROOT / "model/pipeline.joblib"
    return joblib.load(p) if p.exists() else None

model = load_model()
st.title("🛡️ OfferShield")
st.caption("Fake job offer & internship scam detector. A decision-support tool, not a fraud authority.")
if model is None:
    st.error("Model not found. Run `python train.py` first."); st.stop()

EXAMPLES = {
    "Scam example": "Congratulations! You are selected for Data Entry Intern at TechNova without any interview. Pay a registration fee of Rs. 1500 to confirm joining. Share your Aadhaar and bank details on WhatsApp +91 9876543210. Apply within 2 hours, limited seats! Email: technova.hr@gmail.com",
    "Legit example": "Thank you for applying for the Python Developer Intern role at Infosolve, Pune. Your technical interview is on Monday at 11 AM via Google Meet. Please carry your resume and college ID. Reach us at hr@infosolve.com. No fees are charged at any stage.",
}
tab_scan, tab_hist, tab_about = st.tabs(["🔍 Scan a message", "🕘 History", "ℹ️ About & model"])

with tab_scan:
    c1, c2 = st.columns([3, 1])
    with c2:
        ex = st.selectbox("Try an example", ["—"] + list(EXAMPLES))
    if ex != "—":
        st.session_state["txt"] = EXAMPLES[ex]
    text = c1.text_area("Paste the job / internship message", key="txt", height=220,
                        placeholder="Paste text from an email, WhatsApp, Telegram, LinkedIn or a job post…")
    save = st.checkbox("Save this scan to local history (only a hash and metadata are stored, never the text)", value=True)
    if st.button("Analyze", type="primary"):
        if len(text.strip()) < 20:
            st.warning("Please paste a longer message (at least 20 characters).")
        else:
            prob = float(model.predict_proba([text])[0][1])
            flags = core.find_flags(text)
            score = core.combine(prob, flags)
            risk = core.categorize(score)
            if save:
                core.save_scan(text, risk, score, prob, flags)
            icon = {"High Risk": "🔴", "Suspicious": "🟠", "Low Risk": "🟢"}[risk]
            m1, m2, m3 = st.columns(3)
            m1.metric("Risk level", f"{icon} {risk}")
            m2.metric("Combined risk score", f"{score*100:.0f}%")
            m3.metric("ML model probability", f"{prob*100:.0f}%")
            st.progress(score)
            if flags:
                st.subheader("Warning signs found")
                for f in sorted(flags, key=lambda x: -x["weight"]):
                    with st.expander(f"⚠️ {f['label']}", expanded=True):
                        st.write("Matched: " + ", ".join(f"`{m}`" for m in f["matches"][:6]))
                        st.info(f["advice"])
                st.subheader("Highlighted message")
                st.markdown(core.highlight_html(text, flags), unsafe_allow_html=True)
            else:
                st.success("No rule-based warning signs matched.")
            st.subheader("What to do next")
            st.markdown("- Never pay any fee to get a job or internship.\n- Verify the company on its official website and LinkedIn; find contact details yourself.\n"
                        "- Check that the recruiter's email domain matches the company.\n- Don't share Aadhaar, PAN, bank details or OTPs before a verified offer.\n"
                        "- Report scams at **cybercrime.gov.in** or call **1930** (India).")
            st.caption("This score is an indicator, not proof. Always verify the employer independently.")

with tab_hist:
    h = core.load_history()
    if h.empty:
        st.info("No scans saved yet.")
    else:
        st.dataframe(h, width="stretch", hide_index=True)
        st.bar_chart(h["risk"].value_counts())
        if st.button("Clear history"):
            core.clear_history(); st.rerun()

with tab_about:
    st.markdown("**Pipeline:** text cleaning → TF-IDF (1–2 grams) → Logistic Regression → blended with transparent rule checks "
                "(0.6 × model probability + 0.4 × rule evidence).")
    mp = ROOT / "model/metrics.json"
    if mp.exists():
        m = json.load(open(mp))
        st.warning(f"Model trained on: **{m['source']}**")
        s = m.get("1", {})
        a, b, c = st.columns(3)
        a.metric("Precision (scam)", f"{s.get('precision', 0):.2f}"); b.metric("Recall (scam)", f"{s.get('recall', 0):.2f}"); c.metric("F1 (scam)", f"{s.get('f1-score', 0):.2f}")
        st.write("Confusion matrix [[TN, FP], [FN, TP]]:", m["confusion_matrix"])
    st.markdown("**Limitations:** quality depends on training data; scam tactics change; text alone cannot verify a company.")
