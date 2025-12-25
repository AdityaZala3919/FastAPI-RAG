import os
from pathlib import Path
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.schema import Document
from langchain_groq import ChatGroq

API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_pdf(pdf_path: str):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyPDFLoader(file_path=str(pdf_path))
    return loader.load()

embeddings = HuggingFaceEmbeddings(model_name = EMBEDDING_MODEL_NAME)

def chunk_text(text) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    return splitter.split_documents(documents=text)

def get_vectorstore(docs):
    vector_store = Chroma(
        collection_name="collection-test-01",
        embedding_function=embeddings,
        persist_directory="./chroma_langchain_db"
    )
    vector_store.add_documents(documents=docs)
    return vector_store

def get_llm(temperature=0) -> ChatGroq:
    return ChatGroq(
        model=LLM_MODEL,
        api_key=API_KEY,
        temperature=temperature
    )

def get_rag_answer(pdf_path: str, question: str, k: int = 4) -> str:
    docs = load_pdf(pdf_path)
    chunks = chunk_text(docs)
    vector_store = get_vectorstore(docs=chunks)
    llm = get_llm()

    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(d.page_content for d in retrieved_docs)
    prompt = (
    "You are a helpful assistant. Use ONLY the context to answer.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    return llm.invoke(prompt).content

# def rag(pdf_path: str):
#     docs = load_pdf(pdf_path)

#     chunks = chunk_text(docs)

#     # embeddings = HuggingFaceEmbeddings(model_name = EMBEDDING_MODEL_NAME)

#     # vector_store = Chroma(
#     #     collection_name="collection-test-01",
#     #     embedding_function=embeddings,
#     #     persist_directory="./chroma_langchain_db"
#     # )
#     # vector_store.add_documents(documents=chunks)

#     vector_store = get_vectorstore(docs=chunks)

#     llm = get_llm()