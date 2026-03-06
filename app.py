import streamlit as st
import pandas as pd
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Financial Advisor Chatbot")
st.title("Financial Advisor Chatbot")

# ---------------- CHAT HISTORY ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------- DATASET ----------------
df = pd.read_csv("Financial-QA-10k.csv")

df["question"] = df["question"].fillna("").str.lower()
df["answer"] = df["answer"].fillna("")

# ---------------- EMBEDDING MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

@st.cache_resource
def create_embeddings(questions):
    return model.encode(questions, show_progress_bar=True)

question_embeddings = create_embeddings(df["question"].tolist())

# ---------------- USER INPUT ----------------
query = st.chat_input("Ask a financial question:")

if query:
    query = query.lower()

    # Store user message
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.write(query)

    # -------- SEMANTIC RETRIEVAL --------
    query_embedding = model.encode([query])
    similarity_scores = cosine_similarity(query_embedding, question_embeddings)

    best_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_index]

    threshold = 0.30

    if best_score > threshold:

        context = df.iloc[best_index]["answer"]

        # -------- CONVERSATIONAL MEMORY --------
        history_text = ""
        for msg in st.session_state.messages[-6:]:
            history_text += f"{msg['role']}: {msg['content']}\n"

        prompt = f"""
You are a financial assistant.

Use the conversation history and context to answer clearly.

Conversation History:
{history_text}

Context:
{context}

User Question:
{query}

Answer clearly and concisely:
"""

        # -------- LLM GENERATION (RAG) --------
        response = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response["message"]["content"]

        # Store assistant reply
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        with st.chat_message("assistant"):
            st.write(answer)

        st.caption(f"Similarity score: {round(best_score,3)}")

    else:
        st.warning("No confident semantic match found.")