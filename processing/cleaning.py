from langchain_core.documents import Document
import re
from typing import List

def clean_text(text: str) -> str:
    """
    clean raw text by removing special characters and extra whitespace and unwanted special characters.
    Args:
        text (str): The raw text to be cleaned.
    """

    text = re.sub(r'\s+', ' ', text)           # normalize whitespace
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)  # remove non-printable chars
    text = text.strip()
    return text

def clean_documents(documents: List[Document]) -> List[Document]:
    """
    Clean the page_content of each Document in the list using the clean_text function.
    
    Args:
        documents (List[Document]): List of langchain Document objects to be cleaned.
    Returns:
        List[Document]: List of cleaned langchain Document objects.
    """

    cleaned_docs = []
    for doc in documents:
        clean_text = clean_text(doc.page_content)
        cleaned_docs.append(
            Document(page_content=clean_text, metadata=doc.metadata)
        )
    return cleaned_docs