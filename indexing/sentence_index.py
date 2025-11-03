from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from config.settings import VECTOR_DB_PATH, OPENAI_API_KEY
import spacy
from config.settings import SENTENCE_INDEX_PATH
import os

nlp = spacy.load("en_core_web_sm")

def _split_into_sentence_windows(text: str, window_size: int = 3, step: int = 1) -> List[str]:
    """
    Splits a text into overlapping sentence windows.
    Example: window_size=3, step=1 → [s1+s2+s3], [s2+s3+s4], [s3+s4+s5] ...
    """
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

    windows = []
    for i in range(0, len(sentences) - window_size + 1, step):
        window = " ".join(sentences[i:i + window_size])
        windows.append(window)

    # Handle shorter text edge case
    if not windows and sentences:
        windows = [" ".join(sentences)]
    return windows

def build_sentence_index(
    documents: List[Document],
    persist_dir: str = None,
    window_size: int = 3,
    step: int = 1
):
    """
    Builds and saves a sentence-window-based FAISS vector index for context-aware retrieval.

    Args:
        documents (List[Document]): List of processed LangChain Documents
        persist_dir (str): Directory path to store the index
        window_size (int): Number of sentences per window
        step (int): Sliding step size between windows

    Returns:
        FAISS: The built FAISS sentence index
    """
    if not documents:
        raise ValueError("❌ No documents provided for building the sentence index.")

    persist_dir = persist_dir or str(SENTENCE_INDEX_PATH)
    os.makedirs(persist_dir, exist_ok=True)

    print(f"🧠 Building Sentence Index at '{persist_dir}' (window_size={window_size}, step={step}) ...")

    sentence_docs = []
    for doc in documents:
        windows = _split_into_sentence_windows(doc.page_content, window_size, step)
        for i, w in enumerate(windows):
            sentence_docs.append(
                Document(
                    page_content=w,
                    metadata={**doc.metadata, "sentence_window_id": i}
                )
            )

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    index = FAISS.from_documents(sentence_docs, embedding=embeddings)
    index.save_local(persist_dir)

    print(f"✅ Sentence index built and saved successfully with {len(sentence_docs)} sentence windows.")
    return index



def load_sentence_index(faiss_path: str = "data/indexes/sentence_index"):
    """
    Loads an existing FAISS sentence index from disk.
    """
    from pathlib import Path
    path = Path(faiss_path)
    if not path.exists():
        raise FileNotFoundError(f"❌ No sentence index found at {faiss_path}")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    index = FAISS.load_local(
        folder_path=faiss_path,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
    print(f"📦 Loaded sentence index from {faiss_path}")
    return index


def query_sentence_index(query: str, k: int = 5, faiss_path: str = "data/indexes/sentence_index"):
    """
    Queries the sentence index for top-k context windows.
    """
    index = load_sentence_index(faiss_path)
    results = index.similarity_search(query, k=k)
    print(f"🔍 Found {len(results)} relevant sentence windows for query: '{query}'")
    return results