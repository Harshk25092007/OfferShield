"""Shared logic: text cleaning, rule-based red flags, SQLite history."""
import re, html, sqlite3, hashlib, datetime, pathlib

def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " urltoken ", t)
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", " emailtoken ", t)
    t = re.sub(r"(₹|rs\.?|inr)\s*[\d,]+", " moneytoken ", t)
    return re.sub(r"\s+", " ", t).strip()

# (label, regex, weight, advice)
RULES = [
    ("Asks for upfront money", r"(registration|training|security|refundable|processing|kit|laptop|interview|joining|verification|onboarding)\s*(fee|fees|charge|charges|deposit|amount)|pay\s+(a\s+)?(small\s+)?(fee|₹|rs\.?|inr)|\b(deposit|send)\s+(₹|rs\.?|inr)?\s*\d+",
     35, "Real employers never charge candidates. Do not pay anything to 'secure' a job."),
    ("Guaranteed selection / no interview", r"100%\s*(selection|placement|job)|guaranteed\s+(job|selection|placement)|without\s+(any\s+)?interview|no\s+interview|direct\s+(joining|selection)|selected\s+without",
     25, "Genuine hiring involves screening. 'Selected without interview' is a major red flag."),
    ("Urgency / pressure", r"apply\s+within\s+\d+\s*(hours?|hrs|minutes?)|limited\s+(seats|slots|vacancies)|last\s+chance|immediately|urgent(ly)?|hurry|offer\s+expires|today\s+only",
     12, "Scammers rush you so you don't verify. Take time to research the employer."),
    ("Unofficial email domain", r"[\w.+-]+@(gmail|yahoo|hotmail|outlook|rediffmail|proton(mail)?|ymail)\.(com|in|me)",
     15, "Companies use their own domain (name@company.com). Verify the recruiter on the official website."),
    ("Moves chat to WhatsApp / Telegram", r"whats\s*app|telegram|signal\s+app|text\s+(us|me)\s+on",
     12, "Be cautious when recruiters push you to private chat apps. Ask for an official email or call."),
    ("Requests sensitive data", r"aadhaar|aadhar|\bpan\s*(card|number)?\b|bank\s+(account|details|statement)|\botp\b|\bcvv\b|passport\s+(copy|scan)|upi\s*(pin|id)|password|debit\s+card|credit\s+card",
     25, "Never share bank, Aadhaar/PAN, OTP or passwords before a verified offer and official onboarding."),
    ("Unrealistic earnings", r"earn\s+(up\s+to\s+)?(₹|rs\.?|inr)?\s*[\d,]{4,}\s*(/|per)?\s*(day|daily|hour|week)|(₹|rs\.?|inr)\s*[\d,]{4,}\s*(/|per)\s*(day|daily)|earn\s+lakhs|easy\s+money|high\s+(salary|income)\s+for\s+(simple|easy)",
     22, "Very high pay for easy, no-skill work is a classic scam pattern."),
    ("Low-effort work-from-home bait", r"(work|earn)\s+from\s+home|part[\s-]*time\s+(job|work)|data\s+entry|typing\s+job|like\s+(and\s+)?(subscribe|videos?)|no\s+(experience|skills?|qualification)\s+(needed|required)",
     8, "Check the company, role and who is paying you before engaging."),
    ("Mentions payment by cheque / buying equipment", r"cheque|check\s+will\s+be\s+sent|purchase\s+(the\s+)?(equipment|software|gift\s*cards?)|reimburse",
     20, "Overpayment/equipment-purchase tricks are common. Never deposit and forward money."),
]
COMPILED = [(l, re.compile(p, re.I), w, a) for l, p, w, a in RULES]

def find_flags(text: str):
    flags = []
    for label, rx, w, adv in COMPILED:
        spans = [(m.start(), m.end()) for m in rx.finditer(text)]
        if spans:
            flags.append({"label": label, "weight": w, "advice": adv, "spans": spans,
                          "matches": sorted({text[s:e].strip() for s, e in spans})})
    return flags

def rule_score(flags) -> float:
    return min(1.0, sum(f["weight"] for f in flags) / 70)

def highlight_html(text: str, flags) -> str:
    spans = sorted(s for f in flags for s in f["spans"])
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out, pos = [], 0
    for s, e in merged:
        out += [html.escape(text[pos:s]), "<mark>", html.escape(text[s:e]), "</mark>"]
        pos = e
    out.append(html.escape(text[pos:]))
    return "<div style='white-space:pre-wrap;line-height:1.6'>" + "".join(out) + "</div>"

def categorize(score: float) -> str:
    return "High Risk" if score >= 0.65 else "Suspicious" if score >= 0.35 else "Low Risk"

def combine(model_prob: float, flags) -> float:
    """Blend ML probability with rule evidence; strong rules can lift a low model score."""
    return round(min(1.0, 0.6 * model_prob + 0.4 * rule_score(flags)), 3)

# ---- SQLite history (stores a hash + metadata, never the message text) ----
DB = pathlib.Path(__file__).parent / "history.db"

def _conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, risk TEXT, score REAL, model_prob REAL, flags TEXT, chars INTEGER, text_hash TEXT)""")
    return c

def save_scan(text, risk, score, model_prob, flags):
    with _conn() as c:
        c.execute("INSERT INTO scans(ts,risk,score,model_prob,flags,chars,text_hash) VALUES(?,?,?,?,?,?,?)",
                  (datetime.datetime.now().isoformat(timespec="seconds"), risk, score, model_prob,
                   "; ".join(f["label"] for f in flags), len(text),
                   hashlib.sha256(text.encode()).hexdigest()[:12]))

def load_history(limit=200):
    import pandas as pd
    with _conn() as c:
        return pd.read_sql_query("SELECT ts,risk,score,flags,chars,text_hash FROM scans ORDER BY id DESC LIMIT ?", c, params=(limit,))

def clear_history():
    with _conn() as c:
        c.execute("DELETE FROM scans")
