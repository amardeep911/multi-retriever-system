from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_community.document_transformers import Html2TextTransformer

def load_url_documents(urls: list[str]):
    """
    Loads webpage text using AsyncHtmlLoader (handles dynamic HTML better).
    Converts HTML → clean text.
    """
    if not urls:
        raise ValueError("❌ No URLs provided to load.")

    print(f"🌐 Loading {len(urls)} URL(s)...")
    loader = AsyncHtmlLoader(urls)
    docs = loader.load()

    # Convert HTML to plain text
    html2text = Html2TextTransformer()
    documents = html2text.transform_documents(docs)

    # Add metadata for traceability
    for doc, url in zip(documents, urls):
        doc.metadata["source"] = url
        doc.metadata["loader_type"] = "url"

    print(f"✅ Loaded {len(documents)} documents from URLs.")
    return documents
