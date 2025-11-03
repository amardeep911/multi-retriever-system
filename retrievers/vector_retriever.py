# retrievers/vector_retriever.py

from typing import List
from langchain_core.documents import Document
from indexing.vector_index import load_vector_index
from config.settings import VECTOR_DB_PATH

class VectorRetriever:
    """
    A semantic retriever that queries the Chroma vector index
    to find text chunks semantically similar to a user query.
    """

    def __init__(self, persist_dir: str = None):
        self.persist_dir = persist_dir or str(VECTOR_DB_PATH)
        self.db = None

    def _ensure_loaded(self):
        """
        Load the Chroma index if not already loaded.
        """
        if self.db is None:
            print(f"📦 Loading vector index from {self.persist_dir} ...")
            self.db = load_vector_index(self.persist_dir)
            print("✅ Vector index loaded and ready for retrieval.")

    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """
        Retrieve top-k most semantically relevant chunks for a given query.

        Args:
            query (str): The user query.
            k (int): Number of top results to return.

        Returns:
            List[Document]: Top-k retrieved documents.
        """
        self._ensure_loaded()

        print(f"🔍 Running semantic search for query: '{query}' (top {k}) ...")
        results = self.db.similarity_search(query, k=k)
        print(f"✅ Retrieved {len(results)} results from vector index.")
        return results
