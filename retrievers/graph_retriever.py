# retrievers/graph_retriever.py

from typing import List
from langchain_core.documents import Document
from indexing.graph_index import load_graph_index, query_graph_index
from config.settings import GRAPH_INDEX_PATH
import re

class GraphRetriever:
    """
    A retriever that explores the Knowledge Graph (NetworkX)
    to find related entities and their associated text chunks.
    """

    def __init__(self, persist_path: str = None):
        self.persist_path = persist_path or str(GRAPH_INDEX_PATH)
        self.graph = None

    def _ensure_loaded(self):
        """
        Load the graph index if not already loaded.
        """
        if self.graph is None:
            print(f"📦 Loading graph index from {self.persist_path} ...")
            self.graph = load_graph_index()
            print("✅ Graph index loaded successfully.")

    def _extract_entities_from_query(self, query: str) -> List[str]:
        """
        A simple heuristic-based entity extractor.
        (You could replace this later with spaCy or an LLM for better accuracy.)
        """
        # Extract capitalized words or keywords (very naive approach for now)
        possible_entities = re.findall(r"\b[A-Z][a-zA-Z0-9_]+\b", query)
        return list(set(possible_entities))

    def retrieve(self, query: str, documents: List[Document], max_depth: int = 2, k: int = 5) -> List[Document]:
        """
        Retrieve documents based on entity relationships in the graph.

        Args:
            query (str): The user query.
            documents (List[Document]): Full list of chunked documents to filter.
            max_depth (int): Graph traversal depth.
            k (int): Number of results to return.

        Returns:
            List[Document]: Documents related to query entities.
        """
        self._ensure_loaded()

        # Step 1: Extract entities from the user query
        entities = self._extract_entities_from_query(query)
        if not entities:
            print("⚠️ No entities found in query. Graph retriever skipped.")
            return []

        print(f"🔍 Extracted entities from query: {entities}")

        # Step 2: Explore related entities in graph
        related_entities = set()
        for ent in entities:
            related = query_graph_index(ent, max_depth=max_depth)
            related_entities.update(related)

        all_related = list(set(entities + list(related_entities)))
        print(f"🧠 Related entities (depth={max_depth}): {all_related}")

        # Step 3: Filter documents that mention any related entity
        matched_docs = []
        for doc in documents:
            text = doc.page_content.lower()
            if any(ent.lower() in text for ent in all_related):
                matched_docs.append(doc)

        print(f"📄 Found {len(matched_docs)} documents mentioning related entities.")

        # Step 4: Return top-k (simple heuristic)
        return matched_docs[:k]
