from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from config.settings import VECTOR_DB_PATH, OPENAI_API_KEY
from utils.metadata_utils import filter_complex_metadata
def build_vector_index(documents: List[Document], persist_dir: str = None):
    """
    Creates a new Chroma vector index from provided documents.
    Filters complex metadata (lists, dicts, etc.) before saving.
    """
    if not documents:
        raise ValueError("❌ No documents provided for vector index creation.")

    persist_directory = persist_dir or str(VECTOR_DB_PATH)
    Path(persist_directory).mkdir(parents=True, exist_ok=True)

    print(f"⚙️ Building vector index at: {persist_directory}")

    # 🧹 Clean metadata
    cleaned_docs = [filter_complex_metadata(doc) for doc in documents]

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    vectordb = Chroma.from_documents(
        documents=cleaned_docs,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectordb.persist()
    print(f"✅ Vector index built successfully with {len(cleaned_docs)} chunks.")

    return vectordb

def load_vector_index(persist_dir: str = None):
    """
    Loads an existing Chroma vector index from disk.
    """
    persist_directory = persist_dir or str(VECTOR_DB_PATH)
    if not Path(persist_directory).exists():
        raise FileNotFoundError(f"❌ No existing vector index found at {persist_directory}")

    print(f"⚙️ Loading vector index from: {persist_directory}")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    # ✅ FIXED: use embedding_function instead of embedding
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )

    print(f"✅ Vector index loaded from {persist_directory}.")
    return db


def query_vector_index(query: str, k:int = 5, persist_dir: str = None):
    """
    Query the Chroma index for top-k similar chunks.
    """

    db = load_vector_index(persist_dir)
    results = db.similarity_search(query, k=k)

    return results
     