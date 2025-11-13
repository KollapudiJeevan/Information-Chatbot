import os, json, logging, smtplib, re
from email.message import EmailMessage
from typing import List, Tuple, Optional

from flask import Flask, request, jsonify, render_template, url_for
from dotenv import load_dotenv

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import mysql.connector
from openai import OpenAI  # optional (can be disabled)

# -------------------- setup --------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)

# ---- MySQL config ----
DB = dict(
    host=os.getenv("DB_HOST", "127.0.0.1"),
    port=int(os.getenv("DB_PORT", "3306")),
    database=os.getenv("DB_NAME", "chatbot_db"),
    user=os.getenv("DB_USER", "chatbot_user"),
    password=os.getenv("DB_PASS", "Jeevan_2002"),
)

# ---- SMTP config (for sending email from the contact form) ----
SMTP_HOST = os.getenv("SMTP_HOST")          # e.g., smtp.gmail.com
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER")          # e.g., yourgmail@gmail.com
SMTP_PASS = os.getenv("SMTP_PASS")          # app password
SMTP_USE_TLS = os.getenv("SMTP_USE_TLS", "1") == "1"

# ---- Fallback behavior flags ----
# Default GPT fallback ON (safer). Turn off by setting USE_GPT_FALLBACK=0 in .env
USE_GPT_FALLBACK = os.getenv("USE_GPT_FALLBACK", "1") == "1"
OPENAI_MODEL     = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_KEY       = os.getenv("OPENAI_API_KEY")
client = None
if USE_GPT_FALLBACK and OPENAI_KEY:
    try:
        client = OpenAI(api_key=OPENAI_KEY)
    except Exception as e:
        logging.exception("OpenAI init failed: %s", e)
        client = None

# ---- load local models and metadata ----
clf = joblib.load("models/faq_clf.joblib")
with open("models/faq_meta.json", "r", encoding="utf-8") as fp:
    META = json.load(fp)  # { "ids": [...], "questions": [...], "answers": [...] }

IDS:   List[int] = [int(x) for x in META["ids"]]
QUEST: List[str] = META["questions"]
ANS:   List[str] = META["answers"]
logging.info("Loaded %d FAQs", len(QUEST))

# Lightweight semantic search (TF-IDF, in-memory)
_VEC = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
_FAQ_MATRIX = _VEC.fit_transform(QUEST)

app = Flask(__name__)

# -------------------- helpers --------------------
def contact_url_for_query(q: str) -> Optional[str]:
    """Return a prefilled /contact URL if the user intent looks like reporting or a dept contact."""
    contact_id = detect_contact_intent(q)
    if contact_id:
        return url_for(
            "contact_form",
            subject=q,
            message="Please help with this request.",
            to=str(contact_id),
            _external=True
        )
    # If no matched role, still allow generic contact as a fallback:
    return url_for("contact_form", subject=q, _external=True)

def get_db():
    return mysql.connector.connect(
        host=DB["host"],
        port=DB["port"],
        database=DB["database"],
        user=DB["user"],
        password=DB["password"],
    )

def send_email(to_addr: str, subject: str, body: str) -> bool:
    if not (SMTP_HOST and SMTP_USER and SMTP_PASS):
        app.logger.warning("SMTP not configured; skipping email send.")
        return False
    msg = EmailMessage()
    msg["From"] = SMTP_USER
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body)
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as s:
        if SMTP_USE_TLS:
            s.starttls()
        s.login(SMTP_USER, SMTP_PASS)
        s.send_message(msg)
    return True

def classify(question: str) -> Tuple[int, float]:
    proba = clf.predict_proba([question])[0]
    classes = clf.named_steps["lr"].classes_
    best_i = int(proba.argmax())
    return int(classes[best_i]), float(proba[best_i])

def topk_tfidf(question: str, k: int = 3):
    if not question.strip():
        return []
    qv = _VEC.transform([question])
    sims = (_FAQ_MATRIX @ qv.T).toarray().ravel()
    if np.all(sims == 0):
        return []
    idxs = sims.argsort()[-k:][::-1]
    return [(IDS[i], ANS[i], float(sims[i]), QUEST[i]) for i in idxs]

# --- tiny curated knowledge base to avoid wrong answers ---
KB_PATTERNS = [
    # greetings
    (r"^\s*(hi|hello|hey)\b",
     "Hi! I’m the UMKC info assistant. Ask me about hours, parking, Wi-Fi, advising, or general UMKC info."),
    # UMKC name / full form
    (r"\b(full\s*form|stand(s)?\s*for)\b.*\bumkc\b",
     "UMKC stands for University of Missouri–Kansas City."),
    # location
    (r"\bwhere\b.*\b(umkc|campus)\b.*\b(located|address|location)\b",
     "UMKC is in Kansas City, Missouri, USA."),
    # library hours (safe summary)
    (r"\b(library|elib|miller\s*nichols|mnlf)\b.*\b(hour|time|open|opening)\b",
     "UMKC library hours vary by day and term; weekdays are usually longer than weekends. For today’s exact schedule, check the library site or use the Contact button."),
    # wifi/account help
    (r"\b(wifi|wi[- ]?fi|network)\b.*\b(password|reset|login)\b",
     "For Wi-Fi or account help, the IT Helpdesk can assist. Use the Contact button if you need staff support."),
]

def kb_answer(q: str) -> Optional[str]:
    text = (q or "").lower()
    for pat, ans in KB_PATTERNS:
        if re.search(pat, text):
            return ans
    return None

# --- intent routing (more explicit so normal Qs don’t auto-escalate) ---
INTENT_MAP = {
    r"\b(report|submit (a )?ticket|raise (an )?issue|complain(t)?)\b": "helpdesk",
    r"\b(parking (ticket|fine|appeal)|permit issue)\b": "parking",
    r"\b(advis(e|ing)|advisor appointment|enroll(ment)?|registration problem)\b": "advis",
}

def find_contact_id_by_role_substring(substr: str) -> Optional[int]:
    substr = (substr or "").lower()
    try:
        conn = get_db()
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id, role FROM contacts WHERE active=1 ORDER BY role")
        for row in cur.fetchall():
            if substr in (row["role"] or "").lower():
                return int(row["id"])
    finally:
        try:
            cur.close(); conn.close()
        except Exception:
            pass
    return None

def detect_contact_intent(text: str) -> Optional[int]:
    t = (text or "").lower()
    for pat, role_sub in INTENT_MAP.items():
        if re.search(pat, t):
            return find_contact_id_by_role_substring(role_sub)
    return None

def ask_gpt_fallback(user_q: str, context_snips: str, facts: str, allow_general: bool) -> str:
    """
    If allow_general=True: model may use general knowledge when facts/snippets don't cover it.
    If allow_general=False: model must answer ONLY from facts/snippets or say "I'm not sure."
    """
    if not (USE_GPT_FALLBACK and client):
        return ""

    if allow_general:
        system = (
            "You are a helpful UMKC info assistant. Use the FAQ SNIPPETS and FACTS below if relevant. "
            "If they don't contain the answer, you may answer from general knowledge. "
            "However, for operational details that frequently change (exact hours today, fees, passwords, "
            "private emails), prefer to say “I'm not sure” or suggest contacting staff.\n\n"
            f"FACTS:\n{facts}\n\nFAQ SNIPPETS:\n{context_snips}".strip()
        )
    else:
        system = (
            "You are a UMKC info assistant. Answer ONLY using the FACTS and FAQ SNIPPETS provided. "
            "If the answer isn't directly supported, say “I'm not sure.” "
            "Do not invent details.\n\n"
            f"FACTS:\n{facts}\n\nFAQ SNIPPETS:\n{context_snips}".strip()
        )

    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0.0,   # deterministic
            top_p=1,
            max_tokens=220,
            messages=[{"role":"system","content":system},
                      {"role":"user","content":user_q}],
            timeout=12,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        app.logger.exception("OpenAI call failed: %s", e)
        return ""


# -------------------- routes --------------------
@app.get("/")
def home():
    return render_template("index.html")

@app.post("/chat")

def chat():
    data = request.get_json(silent=True) or {}
    q = (data.get("message") or "").strip()
    if not q:
        return jsonify({"error":"message required"}), 400

    app.logger.info("Q: %s", q)

    # 1) KB quick answers
    kb = kb_answer(q)
    if kb:
        payload = {
            "answer": kb,
            "source": ["kb"],
            "confidence": 0.9
        }
        # attach a contact link if the text looks like report/complaint
        cu = contact_url_for_query(q)
        if cu and re.search(r"\breport|complain|issue|ticket|appeal\b", q.lower()):
            payload["contact_url"] = cu
        app.logger.info("ANSWER via KB")
        return jsonify(payload), 200

    # 2) Classifier
    try:
        pred_id, pred_conf = classify(q)
    except Exception as e:
        app.logger.warning("Classifier error: %s", e)
        pred_id, pred_conf = None, 0.0

    if pred_id in IDS and pred_conf >= 0.30:
        i = IDS.index(pred_id)
        payload = {
            "answer": ANS[i],
            "source": [f"classifier faq:{pred_id}"],
            "confidence": round(pred_conf, 3),
        }
        cu = contact_url_for_query(q)
        if cu and re.search(r"\breport|complain|issue|ticket|appeal\b", q.lower()):
            payload["contact_url"] = cu
        app.logger.info("ANSWER via classifier conf=%.3f (faq_id=%s)", pred_conf, pred_id)
        return jsonify(payload), 200

    # 3) TF-IDF
    top = topk_tfidf(q, k=3)
    if top:
        best_id, best_answer, best_sim, best_q = top[0]
        if best_sim >= 0.30:
            payload = {
                "answer": best_answer,
                "source": [f"semantic faq:{best_id}"],
                "confidence": round(best_sim, 3),
            }
            cu = contact_url_for_query(q)
            if cu and re.search(r"\breport|complain|issue|ticket|appeal\b", q.lower()):
                payload["contact_url"] = cu
            app.logger.info("ANSWER via tfidf sim=%.3f (faq_id=%s)", best_sim, best_id)
            return jsonify(payload), 200

    # 4) GPT fallback (optional)
    if USE_GPT_FALLBACK:
        context_snips = ""
        if top:
            context_snips = "\n\n".join([f"Q: {t[3]}\nA: {t[1]}" for t in top])

        facts = "\n".join([a for _, a in KB_PATTERNS])
        sensitive = bool(re.search(r"\b(hours?|today|fee|price|amount|password|login|email|contact)\b", q.lower()))
        allow_general = not sensitive

        gpt_text = ask_gpt_fallback(q, context_snips, facts, allow_general)
        if gpt_text:
            payload = {
                "answer": gpt_text,
                "source": ["gpt_fallback"],
                "confidence": 0.5
            }
            # If user said report/complain, attach the button even though GPT answered
            cu = contact_url_for_query(q)
            if cu and re.search(r"\breport|complain|issue|ticket|appeal\b", q.lower()):
                payload["contact_url"] = cu
            app.logger.info("ANSWER via gpt_fallback (general=%s)", allow_general)
            return jsonify(payload), 200

    # 5) If nothing answered → escalate (same as before)
    contact_url = contact_url_for_query(q)
    app.logger.info("ESCALATE no answer")
    return jsonify({
        "answer": "I’m not sure. Would you like to contact the right department?",
        "source": ["escalate"],
        "confidence": 0.0,
        "contact_url": contact_url
    }), 200

    # 6) Final fallback if no intent either
    contact_url = url_for("contact_form", subject=q, _external=True)
    app.logger.info("ESCALATE no answer")
    return jsonify({
        "answer": "I’m not sure. Would you like to contact the right department?",
        "source": ["escalate"],
        "confidence": 0.0,
        "contact_url": contact_url
    }), 200

# ---------- Contact flow ----------
@app.get("/contact")
def contact_form():
    """Render a contact form with contacts loaded from MySQL."""
    subject_prefill = (request.args.get("subject") or "").strip()
    message_prefill = (request.args.get("message") or "").strip()
    user_email_prefill = (request.args.get("email") or "").strip()
    wanted_to = (request.args.get("to") or "").strip()  # can be id or role substring

    try:
        conn = get_db()
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id, role, email FROM contacts WHERE active=1 ORDER BY role")
        contacts = cur.fetchall()
    finally:
        try:
            cur.close(); conn.close()
        except Exception:
            pass

    # resolve selected_id (if 'to' provided)
    selected_id: Optional[int] = None
    if wanted_to.isdigit():
        selected_id = int(wanted_to)
    elif wanted_to:
        for c in contacts:
            if wanted_to.lower() in (c["role"] or "").lower():
                selected_id = int(c["id"]); break

    return render_template(
        "contact.html",
        contacts=contacts,
        subject_prefill=subject_prefill,
        message_prefill=message_prefill,
        user_email_prefill=user_email_prefill,
        selected_id=selected_id
    )

@app.post("/contact")
def contact_submit():
    form = request.form
    subject = (form.get("subject") or "").strip()
    to_id   = int(form.get("to_contact_id") or 0)
    message = (form.get("message") or "").strip()
    user_email = (form.get("user_email") or "").strip()

    if not subject or not message or not to_id:
        return "Missing fields", 400

    # Lookup contact email
    to_email = None
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT email FROM contacts WHERE id=%s AND active=1", (to_id,))
        row = cur.fetchone()
        if row:
            to_email = row[0]
        else:
            return "Invalid contact", 400
    finally:
        try:
            cur.close(); conn.close()
        except Exception:
            pass

    # Save ticket
    try:
        conn2 = get_db()
        cur2 = conn2.cursor()
        cur2.execute(
            "INSERT INTO tickets (subject, to_contact_id, message, user_email) VALUES (%s,%s,%s,%s)",
            (subject, to_id, message, user_email or None),
        )
        conn2.commit()
        ticket_id = cur2.lastrowid
    finally:
        try:
            cur2.close(); conn2.close()
        except Exception:
            pass

    # Email the department
    body = f"""Ticket #{ticket_id}

Subject: {subject}
From: {user_email or '(not provided)'}
To: {to_email}

Message:
{message}
"""
    ok = False
    try:
        ok = send_email(to_email, f"[UMKC Chatbot] {subject}", body)
    except Exception as e:
        app.logger.exception("Email send failed: %s", e)

    msg = "Your request has been sent and logged." if ok else \
          "Your request was logged, but email could not be sent (SMTP not configured)."
    return render_template("contact_success.html", msg=msg, ticket_id=ticket_id)

@app.get("/health")
def health():
    return "ok", 200

if __name__ == "__main__":
    # No debug reloader (avoids double-run of model load)
    app.run(host="127.0.0.1", port=5000, debug=False)
