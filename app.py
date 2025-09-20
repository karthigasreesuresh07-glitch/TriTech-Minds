import os
import fitz  # PyMuPDF
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# -----------------------
# PDF Utility Functions
# -----------------------
def pdf_to_chunks(pdf_path, chunk_size=500, overlap=50):
    """Extract text from PDF and split into chunks."""
    doc = fitz.open(pdf_path)
    chunks, metadata = [], []
    for page_num, page in enumerate(doc):
        text = page.get_text("text").strip()
        if not text:
            continue  # skip empty pages
        words = text.split()
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
            metadata.append({"page": page_num + 1, "text": chunk, "file": os.path.basename(pdf_path)})
    return chunks, metadata

# -----------------------
# Embedding + FAISS Index
# -----------------------
def build_index(chunks, embed_model):
    """Create FAISS index from text chunks."""
    embeddings = embed_model.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings, dtype="float32"))
    return index

def search_index(query, embed_model, index, metadata, top_k=3):
    """Search FAISS index for most relevant chunks."""
    q_emb = embed_model.encode([query])
    D, I = index.search(np.array(q_emb, dtype="float32"), top_k)
    return [metadata[i] for i in I[0]]

# -----------------------
# Granite AI Model
# -----------------------
@st.cache_resource
def load_models():
    """Load embedding + Granite model."""
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    qa_pipeline = pipeline(
        "text-generation",
        model="ibm-granite/granite-2b-instruct",
        device_map="auto"   # GPU if available
    )
    return embed_model, qa_pipeline

# -----------------------
# Streamlit UI
# -----------------------
def main():
    st.set_page_config(page_title="StudyMate", page_icon="📘", layout="centered")
    st.title("📘 StudyMate — Powered by IBM Granite 2B")
    st.write("Upload your study PDFs and ask questions! ✨")

    embed_model, qa_pipeline = load_models()

    # File uploader
    uploaded_files = st.file_uploader("📂 Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

    if uploaded_files and st.button("📑 Process PDFs"):
        with st.spinner("Processing PDFs... Please wait ⏳"):
            all_chunks, all_metadata = [], []
            os.makedirs("data", exist_ok=True)

            for uploaded in uploaded_files:
                pdf_path = os.path.join("data", uploaded.name)
                with open(pdf_path, "wb") as f:
                    f.write(uploaded.getbuffer())

                chunks, metadata = pdf_to_chunks(pdf_path)
                all_chunks.extend(chunks)
                all_metadata.extend(metadata)

            if not all_chunks:
                st.error("❌ No text could be extracted from the uploaded PDFs.")
            else:
                st.session_state.index = build_index(all_chunks, embed_model)
                st.session_state.metadata = all_metadata
                st.success("✅ PDFs processed successfully!")

    # Question box
    question = st.text_input("❓ Ask a question about your documents:")

    if st.button("🤖 Get Answer") and question:
        if "index" not in st.session_state:
            st.warning("⚠ Please upload and process PDFs first.")
        else:
            results = search_index(question, embed_model, st.session_state.index, st.session_state.metadata)

            # Build context for Granite
            context = "\n".join([r["text"] for r in results])
            prompt = f"""
            You are StudyMate, a helpful AI tutor.
            Answer the question using ONLY the context below.
            If the answer is not found, reply with "Not found in the provided documents."

            CONTEXT:
            {context}

            QUESTION:
            {question}

            ANSWER:
            """

            with st.spinner("Thinking... 🤔"):
                response = qa_pipeline(prompt, max_new_tokens=200, temperature=0.2, do_sample=True)
                answer = response[0]["generated_text"][len(prompt):].strip()

            # Show answer
            st.subheader("💡 Answer")
            st.write(answer if answer else "⚠ No answer generated.")

            # Show sources
            st.subheader("📌 Sources")
            for r in results:
                st.write(f"📄 *{r['file']}* — Page {r['page']}")

if _name_ == "_main_":
    main()