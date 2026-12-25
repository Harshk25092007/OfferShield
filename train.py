"""Train TF-IDF + Logistic Regression.  Usage:
   python train.py                       # uses synthetic demo data (data/sample_dataset.csv)
   python train.py --csv your.csv        # needs columns: text,label (1=scam, 0=legit)
   python train.py --emscad fake_job_postings.csv   # Kaggle EMSCAD (uses 'fraudulent')
"""
import argparse, json, random, pathlib
import pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from core import clean_text

ROOT = pathlib.Path(__file__).parent

def synthetic(n=700, seed=42):
    """DEMO ONLY: template-generated messages so the app runs out of the box."""
    r = random.Random(seed)
    co = ["TechNova", "Infosolve", "BrightPath", "CloudNine", "Zenith Labs", "DataWorks", "Apex Systems"]
    role = ["Python Developer Intern", "Data Analyst", "Content Writer", "Marketing Intern", "Software Engineer", "UI/UX Intern", "Cyber Security Trainee"]
    city = ["Bhopal", "Pune", "Bengaluru", "Hyderabad", "Indore", "Noida", "Chennai"]
    fee = ["registration fee of Rs. 1500", "refundable security deposit of ₹2000", "training fee of Rs 3500", "kit charges of ₹999", "processing fee of Rs. 500"]
    scam = [
        "Congratulations! You are selected for {role} at {co} without any interview. Pay a {fee} to confirm your joining. Contact us on WhatsApp {ph}.",
        "URGENT: Work from home, earn ₹5000 per day. No experience needed. Apply within 2 hours, limited seats. Send {fee} and your Aadhaar and bank details.",
        "Dear candidate, 100% placement guaranteed at {co}. Submit {fee} today. Mail your resume to {co_l}hr@gmail.com or message on Telegram.",
        "Offer letter: {role}, salary Rs. 45,000 per month. Direct joining, no interview. Share PAN card, Aadhaar and OTP for verification. Pay {fee}.",
        "Part time job! Like and subscribe videos, earn Rs 3000 daily. Immediately join our Telegram group. Registration needs a {fee}.",
        "HR {co}: your profile is shortlisted. Purchase the laptop from our vendor, we will reimburse via cheque. Send bank account details on WhatsApp {ph}.",
        "Typing job from home, data entry, no qualification required. Earn lakhs easy money. Hurry, last chance! Deposit {fee} to start.",
    ]
    legit = [
        "{co} is hiring a {role} in {city}. Eligibility: B.Tech/BCA, strong fundamentals. Process: online assessment followed by two technical interviews. Apply at the careers page on our official website.",
        "We are looking for a {role} to join our team at {co}, {city}. Responsibilities include building features, writing tests and collaborating with mentors. Stipend Rs. 15,000 per month. Send your resume to careers@{co_l}.com.",
        "Internship opportunity at {co}: {role}, 3 months, hybrid in {city}. Selection is based on a coding round and HR interview. No fees are charged at any stage of the hiring process.",
        "Dear candidate, thank you for applying for {role} at {co}. Your interview is scheduled on Monday at 11 AM via Google Meet. Please carry your updated resume and college ID.",
        "Job description: {role}. Required skills: Python, SQL, communication. Experience: 0-2 years. Location: {city}. Salary as per industry standards. Apply through our official LinkedIn page.",
        "{co} campus drive at your college next week. Eligible branches: CSE, IT. Stages: aptitude test, technical interview, HR round. Register with your placement cell. Offer details shared after selection.",
        "Offer of employment: {role} at {co}, {city}. CTC as discussed in the interview. Please review the attached offer and reply by email at hr@{co_l}.com within 7 days. Background verification follows joining.",
    ]
    rows = []
    for i in range(n):
        for lab, tpl in ((1, scam), (0, legit)):
            c = r.choice(co)
            t = r.choice(tpl).format(co=c, co_l=c.lower().replace(" ", ""), role=r.choice(role), city=r.choice(city),
                                     fee=r.choice(fee), ph="+91 9" + "".join(str(r.randint(0, 9)) for _ in range(9)))
            if r.random() < 0.3:
                t = t.replace(".", "!") if lab else t
            rows.append((t, lab))
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--emscad")
    a = ap.parse_args()
    if a.emscad:
        d = pd.read_csv(a.emscad).fillna("")
        df = pd.DataFrame({"text": d["title"] + " " + d["company_profile"] + " " + d["description"] + " " + d["requirements"] + " " + d["benefits"],
                           "label": d["fraudulent"]})
        src = "EMSCAD"
    elif a.csv:
        df, src = pd.read_csv(a.csv)[["text", "label"]].dropna(), a.csv
    else:
        df, src = synthetic(), "SYNTHETIC DEMO DATA (not real-world performance)"
        (ROOT / "data").mkdir(exist_ok=True); df.to_csv(ROOT / "data/sample_dataset.csv", index=False)
    df = df.drop_duplicates(subset="text")
    Xtr, Xte, ytr, yte = train_test_split(df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)
    pipe = Pipeline([("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
                     ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    rep = classification_report(yte, pred, output_dict=True, zero_division=0)
    rep.update(source=src, n_train=len(Xtr), n_test=len(Xte), confusion_matrix=confusion_matrix(yte, pred).tolist())
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(pipe, ROOT / "model/pipeline.joblib")
    json.dump(rep, open(ROOT / "model/metrics.json", "w"), indent=2)
    print(src); print(classification_report(yte, pred, zero_division=0)); print(confusion_matrix(yte, pred))

if __name__ == "__main__":
    main()
