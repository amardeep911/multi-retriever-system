import os
from pathlib import Path
from langchain_community.document_loaders import CSVLoader
from langchain_core.documents import Document
import pandas as pd

def load_csv_documents(filepath) -> list[Document]:
    """
    Load CSV file (from local path or Streamlit UploadedFile)
    and return a list of Document objects.

    Each document corresponds to a single row in the CSV and includes:
    - page_content: textual concatenation of all column values
    - metadata: {source: <file_path>, row: <row_number>, headers: <columns>}
    """

    # ✅ Handle Streamlit UploadedFile (in-memory buffer)
    if hasattr(filepath, "name"):
        temp_dir = Path("data/raw")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / filepath.name

        # Save file temporarily to disk
        with open(temp_path, "wb") as f:
            f.write(filepath.getbuffer())

        actual_path = temp_path
    else:
        actual_path = Path(filepath)

    # ✅ Verify file exists
    if not actual_path.exists():
        raise FileNotFoundError(f"CSV not found: {actual_path}")

    try:
        # Load CSV with pandas (better control than CSVLoader for metadata)
        df = pd.read_csv(actual_path)

        documents = []
        for idx, row in df.iterrows():
            # Combine all columns into a readable text block
            text = "\n".join([f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])])
            
            metadata = {
                "source": str(actual_path),
                "row": idx,
                "headers": list(df.columns)
            }

            documents.append(Document(page_content=text, metadata=metadata))

        print(f"📄 Loaded {len(documents)} documents from CSV: {actual_path.name}")

    except Exception as e:
        raise RuntimeError(f"❌ Failed to load CSV document from {actual_path}: {e}")

    # ✅ Remove temp file if it was created from Streamlit upload
    if hasattr(filepath, "name"):
        os.remove(actual_path)

    return documents
