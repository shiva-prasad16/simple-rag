import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -----------------------------
# Sample Documents
# -----------------------------
documents = [
    "Employees receive 12 casual leaves annually.",
    "Medical insurance covers spouse and children.",
    "Employees may work remotely 2 days per week.",
    "Sick leave entitlement is 10 days annually.",
    "Travel expenses require manager approval."
]

# -----------------------------
# Load Models
# -----------------------------
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    generator = pipeline(
        "text-generation",
        model="google/flan-t5-small"
    )
    return embedding_model, generator

embedding_model, generator = load_models()

# -----------------------------
# Create Document Embeddings
# -----------------------------
@st.cache_data
def create_embeddings():
    return embedding_model.encode(documents)

doc_embeddings = create_embeddings()

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Simple RAG Demo", page_icon="🤖")

st.title("🤖 RAG Question Answering")
st.write("Ask a question about the HR policies.")

query = st.text_input("Enter your question")

if st.button("Generate Answer"):

    if query.strip() == "":
        st.warning("Please enter a question.")
    else:

        # -------------------------
        # Retrieve Context
        # -------------------------
        query_embedding = embedding_model.encode([query])

        similarity = cosine_similarity(
            query_embedding,
            doc_embeddings
        )[0]

        best_index = np.argmax(similarity)

        context = documents[best_index]

        # -------------------------
        # Prompt
        # -------------------------
        prompt = f"""
Answer the question using ONLY the context.


Context:
{context}

Question:
{query}

Answer:
"""

        # -------------------------
        # Generate Answer
        # -------------------------
        result = generator(
            prompt,
            max_new_tokens=50
        )

        answer = result[0]["generated_text"]

        # -------------------------
        # Display Results
        # -------------------------
        st.subheader("Retrieved Context")
        st.success(context)


        st.subheader("Prompt")
        st.code(prompt)

        st.subheader("Generated Answer")
        st.info(answer)