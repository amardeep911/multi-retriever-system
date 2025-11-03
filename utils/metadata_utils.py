from langchain_core.documents import Document

def filter_complex_metadata(doc: Document) -> Document:
    """
    Removes or flattens complex metadata types (lists, dicts, sets, etc.)
    from LangChain Document objects to make them safe for vector stores.

    Args:
        doc (Document): LangChain Document object with metadata.

    Returns:
        Document: A cleaned document with metadata values converted to strings.
    """
    cleaned_metadata = {}

    for key, value in doc.metadata.items():
        # Convert unsupported types to string
        if isinstance(value, (list, dict, set, tuple)):
            cleaned_metadata[key] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            cleaned_metadata[key] = value
        else:
            # Fallback for anything unexpected
            cleaned_metadata[key] = str(value)

    return Document(page_content=doc.page_content, metadata=cleaned_metadata)
