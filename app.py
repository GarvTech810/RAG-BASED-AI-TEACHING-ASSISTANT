import json
import re
import streamlit as st
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq

st.set_page_config(page_title="RAG Teaching AI Assistant", page_icon="🎓", layout="wide")

st.title("🎓 RAG-Based Teaching AI Assistant")
st.caption("Ask questions from your lecture notes using semantic search + Groq AI.")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

def split_chunks(text, max_words=110):
    words = re.findall(r"\S+", text)
    return [" ".join(words[i:i+max_words]) for i in range(0, len(words), max_words) if words[i:i+max_words]]

def extract_text(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")
    if name.endswith(".json"):
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        parts = []
        def walk(obj):
            if isinstance(obj, dict):
                if isinstance(obj.get("text"), str):
                    parts.append(obj["text"])
                else:
                    for v in obj.values(): walk(v)
            elif isinstance(obj, list):
                for v in obj: walk(v)
        walk(data)
        return "\n".join(parts)
    if name.endswith(".joblib"):
        import joblib, io
        df = joblib.load(io.BytesIO(raw))
        if isinstance(df, pd.DataFrame) and "text" in df.columns:
            return "\n".join(df["text"].dropna().astype(str).tolist())
        raise ValueError("The joblib file must contain a DataFrame with a 'text' column.")
    raise ValueError("Please upload a .txt, .json, or .joblib transcript file.")

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Groq API Key", type="password", help="Get a key from console.groq.com")
    st.caption("Your key is used only for this session.")
    uploaded = st.file_uploader("Upload lecture transcript", type=["txt", "json", "joblib"])
    st.markdown("---")
    st.write("**How it works**")
    st.write("1. Load lecture transcript")
    st.write("2. Split text into chunks")
    st.write("3. Create semantic embeddings")
    st.write("4. Retrieve relevant chunks with FAISS")
    st.write("5. Generate a grounded answer with Groq")

pasted = st.text_area("Or paste lecture transcript here", height=150, placeholder="Paste your lecture transcript / notes...")
load_clicked = st.button("📚 Process Lecture", type="primary", use_container_width=True)

if load_clicked:
    try:
        source = extract_text(uploaded) if uploaded else pasted
        if not source.strip():
            st.error("Upload a transcript file or paste lecture text first.")
        else:
            chunks = split_chunks(source)
            if not chunks:
                st.error("No usable text found in the source.")
            else:
                with st.spinner("Creating embeddings and FAISS search index..."):
                    model = load_embedder()
                    vectors = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False).astype("float32")
                    index = faiss.IndexFlatL2(vectors.shape[1])
                    index.add(vectors)
                    st.session_state["chunks"] = chunks
                    st.session_state["index"] = index
                    st.session_state["model_ready"] = True
                st.success(f"Lecture processed successfully: {len(chunks)} searchable text chunks created.")
    except Exception as e:
        st.error(f"Could not process the file: {e}")

if st.session_state.get("model_ready"):
    st.subheader("💬 Ask your lecture")
    question = st.text_input("Enter your question", placeholder="Example: Explain the main concept discussed in this lecture.")
    if st.button("Generate Answer", type="primary"):
        if not api_key:
            st.warning("Enter your Groq API key in the sidebar.")
        elif not question.strip():
            st.warning("Type a question first.")
        else:
            with st.spinner("Searching lecture and generating answer..."):
                model = load_embedder()
                q_vec = model.encode([question], convert_to_numpy=True).astype("float32")
                k = min(4, len(st.session_state["chunks"]))
                distances, ids = st.session_state["index"].search(q_vec, k)
                context_chunks = [st.session_state["chunks"][i] for i in ids[0] if i >= 0]
                context = "\n\n".join(f"[{i+1}] {chunk}" for i, chunk in enumerate(context_chunks))
                prompt = (
                    "You are a precise teaching assistant. Answer using ONLY the lecture context below. "
                    "If the answer is not present, say that the lecture does not provide enough information.\n\n"
                    f"LECTURE CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer clearly for a student:"
                )
                try:
                    client = Groq(api_key=api_key)
                    response = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2,
                        max_tokens=500,
                    )
                    st.markdown("### 🧠 AI Answer")
                    st.write(response.choices[0].message.content)
                    with st.expander("🔎 Retrieved lecture context"):
                        for i, chunk in enumerate(context_chunks, 1):
                            st.markdown(f"**Source {i}**")
                            st.write(chunk)
                except Exception as e:
                    st.error(f"Groq API error: {e}")

st.markdown("---")
st.caption("Built with Python • SentenceTransformers • FAISS • Groq • Streamlit")
