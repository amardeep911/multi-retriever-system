# retrievers/multi_retriever.py

from typing import List, Dict
from langchain_core.documents import Document
from retrievers.vector_retriever import VectorRetriever
from retrievers.sentence_window_retriever import SentenceWindowRetriever
# from retrievers.graph_retriever import GraphRetriever


class MultiRetriever:
    """
    Combines results from multiple retrievers (Vector, Sentence, Graph)
    and merges them into a unified, de-duplicated set of documents.
    """

    def __init__(self, persist_dirs: Dict[str, str] = None):
        self.vector_retriever = VectorRetriever(
            persist_dir=persist_dirs.get("vector") if persist_dirs else None
        )
        self.sentence_retriever = SentenceWindowRetriever(
            persist_dir=persist_dirs.get("sentence") if persist_dirs else None
        )
        # self.graph_retriever = GraphRetriever(
        #     persist_path=persist_dirs.get("graph") if persist_dirs else None
        # )

    def retrieve(self, query: str, documents: List[Document], k: int = 5) -> List[Document]:
        """
        Retrieve documents from all retrievers (vector, sentence, graph).
        """
        print("🚀 Running multi-retrieval pipeline...")

        # 1️⃣ Vector Retrieval
        vector_docs = self.vector_retriever.retrieve(query, k=k)

        # 2️⃣ Sentence Retrieval — ✅ Pass documents here!
        sentence_docs = self.sentence_retriever.retrieve(query, documents=documents, k=k)

        # 3️⃣ Graph Retrieval
        # graph_docs = self.graph_retriever.retrieve(query, k=k)

        # 4️⃣ Merge and deduplicate
        all_docs = vector_docs + sentence_docs 
        unique_docs = {doc.page_content: doc for doc in all_docs}.values()

        print(f"✅ Retrieved total {len(unique_docs)} unique documents across retrievers.")
        return list(unique_docs)

    def _deduplicate_documents(self, docs: List[Document]) -> List[Document]:
        """
        Remove duplicate documents based on page content.
        """
        seen = set()
        unique = []
        for doc in docs:
            content_hash = hash(doc.page_content.strip())
            if content_hash not in seen:
                unique.append(doc)
                seen.add(content_hash)
        return unique
