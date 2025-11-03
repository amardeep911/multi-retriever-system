from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List

def chunk_documents(
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> List[Document]:

    """
    Split a list of LangChain Document objects into smaller chunks.
    Each chunk becomes a new Document preserving source metadata.

    Args:
        documents (List[Document]): Cleaned documents
        chunk_size (int): Max number of characters per chunk
        chunk_overlap (int): Overlapping characters between chunks

    Returns:
        List[Document]: List of chunked Document objects
    """

    if not documents:
        raise ValueError("The documents list is empty.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,length_function=len, separators=["\n\n", "\n", ".", "!", "?", " ", ""])

    chunked_documents = []
    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)
        for i, chunk in enumerate(chunks):
            chunked_documents.append(
                Document(
                    page_content=chunk,
                    metadata={**doc.metadata, "chunk_index": i,     "source": doc.metadata.get("source", "unknown")}
                )
            )

    print(f"Chunked {len(documents)} documents into {len(chunked_documents)} chunks.")
    return chunked_documents
