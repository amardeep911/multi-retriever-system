from typing import List
from langchain_core.documents import Document
from indexing.sentence_index import build_sentence_index, load_sentence_index, query_sentence_index
from config.settings import SENTENCE_INDEX_PATH

class SentenceWindowRetriever:
    """
    A retriever that searches or builds the FAISS-based sentence index.
    """

    def __init__(self, persist_dir: str = None):
        self.persist_dir = persist_dir or str(SENTENCE_INDEX_PATH)
        self.db = None

    def _ensure_loaded(self, documents: List[Document] = None):
        """
        Load the FAISS sentence index if not already loaded.
        If index is missing and documents are provided, build it first.
        """
        import os

        if self.db is None:
            if not os.path.exists(self.persist_dir) or not os.listdir(self.persist_dir):
                if documents:
                    print(f"⚙️ No index found. Building new sentence index at {self.persist_dir}...")
                    self.db = build_sentence_index(documents, persist_dir=self.persist_dir)
                    print("✅ Sentence index built and loaded.")
                else:
                    raise FileNotFoundError(
                        f"❌ No sentence index found at {self.persist_dir} "
                        "and no documents provided to build one."
                    )
            else:
                print(f"📦 Loading existing sentence index from {self.persist_dir} ...")
                self.db = load_sentence_index(self.persist_dir)
                print("✅ Sentence index loaded successfully.")

    def retrieve(self, query: str, documents: List[Document] = None, k: int = 5) -> List[Document]:
        """
        Retrieve top-k most contextually relevant sentence windows for a query.
        If index is missing, builds one using the provided documents.
        """
        self._ensure_loaded(documents)
        print(f"🔍 Searching for sentence windows similar to: '{query}' (top {k}) ...")
        results = self.db.similarity_search(query, k=k)
        print(f"✅ Retrieved {len(results)} contextual sentence windows.")
        return results
