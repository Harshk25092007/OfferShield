# OfferShield – Fake Job & Internship Scam Detector
Streamlit + TF-IDF + Logistic Regression + rule-based red flags + SQLite history.

    pip install -r requirements.txt
    python train.py          # demo model on synthetic data
    streamlit run app.py

## Train on real data (important)
- Kaggle EMSCAD: `python train.py --emscad fake_job_postings.csv`
- Your own labelled data: `python train.py --csv data.csv` (columns `text`, `label`; 1 = scam, 0 = legit)
Add real WhatsApp/Telegram/email scam messages (anonymised) for Indian-context accuracy.
The bundled model is trained on template-generated DEMO data, so do not report its metrics as real results.
