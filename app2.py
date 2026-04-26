from dotenv import load_dotenv
load_dotenv()

import os
import shutil
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Chat",
    page_icon="📄",
    layout="wide",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:ital,wght@0,300;0,400;0,600;1,300&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background-color: #f5f2eb;
    color: #1a1a18;
    font-family: 'IBM Plex Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background-color: #1a1a18 !important;
    border-right: none;
}
[data-testid="stSidebar"] * { color: #f5f2eb !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #e8c84a !important;
    font-size: 1rem !important;
    letter-spacing: 0.05em;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #262620 !important;
    border: 1px dashed #e8c84a !important;
    border-radius: 4px !important;
    padding: 8px !important;
}
[data-testid="stFileUploader"] * { color: #f5f2eb !important; }

/* Main title */
h1 {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.6rem !important;
    color: #1a1a18 !important;
    letter-spacing: -0.02em;
    border-bottom: 2px solid #1a1a18;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 0px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.97rem !important;
    line-height: 1.65;
    border: none !important;
    margin-bottom: 0.5rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #e8e4d9 !important;
    border-left: 3px solid #1a1a18 !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: #ffffff !important;
    border-left: 3px solid #e8c84a !important;
}

/* Input */
[data-testid="stChatInput"] textarea {
    background: #ffffff !important;
    color: #1a1a18 !important;
    border: 1px solid #c8c4b8 !important;
    border-radius: 0px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.95rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #1a1a18 !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] button {
    background: #1a1a18 !important;
    border-radius: 0px !important;
    color: #e8c84a !important;
}

/* Status box */
.status-box {
    background: #262620;
    color: #e8c84a;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    padding: 10px 14px;
    border-radius: 3px;
    margin-top: 12px;
    line-height: 1.6;
}

/* Buttons */
.stButton button {
    background: #e8c84a !important;
    color: #1a1a18 !important;
    border: none !important;
    border-radius: 2px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
    width: 100%;
}
.stButton button:hover {
    background: #f0d860 !important;
}

hr { border-color: #2e2e28 !important; opacity: 0.3; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
CHROMA_DIR = "chroma_db_upload"
COLLECTION  = "uploaded_pdf"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Session state ─────────────────────────────────────────────────────────────
if "messages"    not in st.session_state: st.session_state.messages    = []
if "vectorstore" not in st.session_state: st.session_state.vectorstore = None
if "pdf_name"    not in st.session_state: st.session_state.pdf_name    = None
if "doc_count"   not in st.session_state: st.session_state.doc_count   = 0

# ── Cached resources ──────────────────────────────────────────────────────────
@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)

@st.cache_resource
def get_llm():
    return init_chat_model("llama-3.1-8b-instant", model_provider="groq", temperature=0.3, max_tokens=1024)

# ── PDF processing ────────────────────────────────────────────────────────────
def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    loader = PyMuPDFLoader(tmp_path)
    documents = loader.load()
    os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    embeddings = get_embedding_model()
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION
    )
    return vs, len(documents), len(chunks)

# ── RAG query ─────────────────────────────────────────────────────────────────
def rag_answer(question, vectorstore):
    docs = vectorstore.similarity_search(question, k=4)
    context = "\n\n".join([d.page_content for d in docs])

    system = SystemMessage(content=(
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the context provided below. If the answer is not in the context, say "
        "'I could not find that in the document.'\n\n"
        f"Context:\n{context}"
    ))
    history = [system] + [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in st.session_state.messages
    ]
    history.append(HumanMessage(content=question))

    llm = get_llm()
    response = llm.invoke(history)
    return response.content

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📄 Upload PDF")
    uploaded = st.file_uploader("Choose a PDF file", type=["pdf"], label_visibility="collapsed")

    if uploaded:
        if uploaded.name != st.session_state.pdf_name:
            with st.spinner("Processing PDF..."):
                vs, pages, chunks = process_pdf(uploaded)
                st.session_state.vectorstore = vs
                st.session_state.pdf_name    = uploaded.name
                st.session_state.doc_count   = chunks
                st.session_state.messages    = []

        st.markdown(f"""
        <div class="status-box">
        LOADED<br>
        {uploaded.name}<br>
        {st.session_state.doc_count} chunks indexed
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.vectorstore and st.button("Remove PDF"):
        st.session_state.vectorstore = None
        st.session_state.pdf_name    = None
        st.session_state.messages    = []
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
        st.rerun()

# ── MAIN ──────────────────────────────────────────────────────────────────────
st.title("PDF RAG Chat")

if not st.session_state.vectorstore:
    st.info("Upload a PDF from the sidebar to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Ask anything about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching document..."):
                answer = rag_answer(prompt, st.session_state.vectorstore)
            st.write(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})