# ranking/re_ranker.py

from typing import List, Tuple
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from config.settings import OPENAI_API_KEY
import numpy as np


class ReRanker:
    """
    Re-ranks retrieved documents based on semantic similarity between the query
    and each chunk using OpenAI embeddings.
    """

    def __init__(self, model: str = "text-embedding-3-small"):
        self.embeddings = OpenAIEmbeddings(
            model=model,
            openai_api_key=OPENAI_API_KEY
        )

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two embedding vectors."""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def rerank(self, query: str, docs: List[Document], top_n: int = 5) -> List[Tuple[Document, float]]:
        """
        Rerank a list of documents by computing similarity to the query.

        Args:
            query (str): The user's query.
            docs (List[Document]): List of documents to rerank.
            top_n (int): Number of top results to return.

        Returns:
            List[Tuple[Document, float]]: Sorted list of (document, score).
        """
        if not docs:
            print("⚠️ No documents to rerank.")
            return []

        print("🎯 Computing embeddings for reranking...")

        # 1️⃣ Get embedding for query
        query_emb = self.embeddings.embed_query(query)

        # 2️⃣ Compute scores for each doc
        ranked = []
        for doc in docs:
            doc_emb = self.embeddings.embed_query(doc.page_content)
            score = self._cosine_similarity(np.array(query_emb), np.array(doc_emb))
            ranked.append((doc, score))

        # 3️⃣ Sort by similarity score
        ranked.sort(key=lambda x: x[1], reverse=True)

        # 4️⃣ Return top_n
        print(f"✅ Re-ranked {len(docs)} documents, returning top {top_n}.")
        return ranked[:top_n]
