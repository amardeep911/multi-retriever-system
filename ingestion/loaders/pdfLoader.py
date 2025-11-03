from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_core.documents import Document
import os

def load_pdf_documents(filepath) -> list[Document]:
    """
    Load a PDF file (local path or Streamlit UploadedFile) and return a list of Document objects.

    Each document includes:
    - page_content: The text content of the PDF.
    - metadata: {source: <file_path>, page: <page_number>}
    """

    # ✅ Handle Streamlit UploadedFile case
    if hasattr(filepath, "name"):  
        temp_dir = Path("data/raw")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / filepath.name

        # Save temporarily
        with open(temp_path, "wb") as f:
            f.write(filepath.getbuffer())

        actual_path = temp_path
    else:
        actual_path = Path(filepath)

    # ✅ Verify file exists
    if not actual_path.exists():
        raise FileNotFoundError(f"PDF not found: {actual_path}")

    # ✅ Load with PyPDFLoader
    try:
        loader = PyPDFLoader(str(actual_path))
        documents = loader.load()
    except Exception as e:
        raise RuntimeError(f"Failed to load PDF document from {actual_path}: {e}")

    # ✅ Optional cleanup (remove temp file)
    if hasattr(filepath, "name"):
        os.remove(actual_path)

    return documents
