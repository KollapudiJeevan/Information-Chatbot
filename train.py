import os, json, joblib, numpy as np
import mysql.connector
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sentence_transformers import SentenceTransformer

load_dotenv()
DB = dict(
    host=os.getenv("DB_HOST","127.0.0.1"),
    port=int(os.getenv("DB_PORT","3306")),
    database=os.getenv("DB_NAME","chatbot_db"),
    user=os.getenv("DB_USER","chatbot_user"),
    password=os.getenv("DB_PASS","Jeevan_2002"),
)

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

def get_faqs():
    conn = mysql.connector.connect(**DB)
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id, question, answer FROM faqs ORDER BY id")
        return cur.fetchall()
    finally:
        conn.close()

faqs = get_faqs()
if not faqs:
    raise SystemExit("No FAQs found in DB. Insert some questions first.")

# ---- Supervised classifier on (question -> faq_id)
X = [f["question"] for f in faqs]
y = [f["id"] for f in faqs]

clf = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1, lowercase=True)),
    ("lr", LogisticRegression(max_iter=200)),
])
clf.fit(X, y)
joblib.dump(clf, "models/faq_clf.joblib")

# ---- Embeddings for semantic search (fallback before GPT)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode([f["question"] for f in faqs], normalize_embeddings=True)
np.save("data/faq_embeddings.npy", emb)

meta = {"ids":[f["id"] for f in faqs], "questions":X, "answers":[f["answer"] for f in faqs]}
with open("models/faq_meta.json","w",encoding="utf-8") as fp:
    json.dump(meta, fp, ensure_ascii=False, indent=2)

print("Saved models/faq_clf.joblib, models/faq_meta.json, data/faq_embeddings.npy")
