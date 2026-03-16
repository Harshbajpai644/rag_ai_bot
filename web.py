import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="AIML Notes Chatbot")

st.title("📘 AIML Notes Chatbot")

PDF_PATH = "data/notes.pdf"
FAISS_PATH = "faiss_db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if os.path.exists(FAISS_PATH):
    vs = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
else:
    docs = PyPDFLoader(PDF_PATH).load()
    chunks = RecursiveCharacterTextSplitter(500, 50).split_documents(docs)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(FAISS_PATH)

q = st.text_input("Ask a question from your notes:")
if q:
    docs = vs.similarity_search(q, k=3)
    st.subheader("Answer")
    st.write(" ".join(d.page_content for d in docs)[:1200])
