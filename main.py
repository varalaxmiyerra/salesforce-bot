from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import faiss
import os

from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from groq import Groq


app = FastAPI(title="Salesforce Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# =========================
# LOAD DATA
# =========================
SHEET_URL = "https://docs.google.com/spreadsheets/d/1a8wNG-RZjNXe77ESn6OMpinDd80gbBjMMFGDzqmr1s8/export?format=csv"

df = pd.read_csv(SHEET_URL)
df.columns = df.columns.str.strip().str.lower()
df = df.dropna(subset=["question", "answer"]).reset_index(drop=True)
df = df.drop_duplicates(subset=["question", "answer"]).reset_index(drop=True)


def clean_text(text):
    return str(text).replace("\n", " ").strip()

df["question"] = df["question"].apply(clean_text)
df["answer"] = df["answer"].apply(clean_text)
df["combined"] = df["question"] + " " + df["answer"]

# =========================
# LOAD EMBEDDING MODEL
# =========================
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embed_model.encode(df["combined"].tolist()).astype("float32")

# =========================
# FAISS INDEX
# =========================
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# =========================
# GROQ CLIENT
# =========================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# =========================
# REQUEST SCHEMA
# =========================
class QueryRequest(BaseModel):
    query: str

# =========================
# RETRIEVE FUNCTION
# L2 distance -> smaller = better
# =========================
def retrieve(query, k=1):
    query_vec = embed_model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, k)

    results = []
    for rank, idx in enumerate(indices[0]):
        results.append({
            "question": df.iloc[idx]["question"],
            "answer": df.iloc[idx]["answer"],
            "score": float(distances[0][rank])
        })

    return results

# =========================
# RELEVANCE CHECK
# threshold may need tuning
# =========================
def is_relevant(retrieved, threshold=1.2):
    if not retrieved:
        return False
    top_score = retrieved[0]["score"]
    return top_score < threshold

# =========================
# CLASSIFY QUERY
# DOMAIN = Salesforce/dataset type
# GENERAL = open knowledge
# =========================
def classify_query(query):
    prompt = f"""
You are a classifier.

Classify the user query into exactly one label:

1. DOMAIN -> if the question is about Salesforce, CRM actions, leads, cases, opportunities, reports, dashboards, login, navigation, records, workflows, app-specific tasks, or likely answerable from a Salesforce Q&A dataset.

2. GENERAL -> if the question is about broad world knowledge, science, history, math, AI, or anything not specifically about Salesforce usage.

Return only one word:
DOMAIN
or
GENERAL

Query: {query}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    result = response.choices[0].message.content.strip().upper()

    if "GENERAL" in result:
        return "GENERAL"
    return "DOMAIN"

# =========================
# DATASET ANSWER
# =========================
def handle_domain_query(query, retrieved_data):
    context = "\n".join([
        f"Q: {item['question']}\nA: {item['answer']}"
        for item in retrieved_data
    ])

    prompt = f"""
You are a Salesforce assistant.

Use ONLY the dataset context below to answer the question.
Do not add outside knowledge.
If the answer is not clearly available in the context, say exactly:
I don't know based on available data.

Context:
{context}

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()

# =========================
# GENERAL ANSWER
# =========================
def handle_general_query(query):
    prompt = f"""
You are a helpful assistant.

Answer the question clearly and simply.
If the question is not fully clear, answer in the most reasonable way.
If you are unsure, say so briefly.

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    return response.choices[0].message.content.strip()

# =========================
# CHATBOT LOGIC
# =========================
def chatbot(query):
    query_type = classify_query(query)

    if query_type == "GENERAL":
        answer = handle_general_query(query)
        return {
            "route": "GENERAL",
            "score": None,
            "answer": answer,
            "retrieved": []
        }

    retrieved = retrieve(query, k=1)

    if is_relevant(retrieved, threshold=1.2):
        answer = handle_domain_query(query, retrieved)
        route = "DATASET"
    else:
        answer = "I don't know based on available data."
        route = "NO_MATCH"

    return {
        "route": route,
        "score": retrieved[0]["score"] if retrieved else None,
        "answer": answer,
        "retrieved": retrieved
    }

# =========================
# MAIN CHAT ENDPOINT
# =========================
@app.post("/chat")
def chat(request: QueryRequest):
    result = chatbot(request.query)

    return {
        "query": request.query,
        "route": result["route"],
        "score": result["score"],
        "answer": result["answer"],
        "retrieved": result["retrieved"]
    }

# =========================
# HOME
# =========================
@app.get("/")
def home():
    return {"status": "API is running"}