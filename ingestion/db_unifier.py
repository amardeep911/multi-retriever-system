from pathlib import Path
from typing import List
from langchain_core.documents import Document
from config.settings import VECTOR_DB_PATH
from langchain_openai import OpenAIEmbeddings
from config.settings import OPENAI_API_KEY
from langchain_community.vectorstores import Chroma

def insert_into_db(documents: List[Document], persist_dir: str = None):
    """
    Takes a list of langchain Document objects, generate embeddings, and store them into a persistent chroma data vector store.

    Args:
        documents(List[Documents]): List of langchain Document (usually chunked)
        persist_dir (str): Optional directory path to store the vector DB

        Returns:
            Chroma: The updated or newly created Chroma vector store instance.
    """

    if not documents:
        raise ValueError("No documents provided for insertion into the database.")
    
    persist_directory = persist_dir or str(VECTOR_DB_PATH)
    Path(persist_directory).mkdir(parents=True, exist_ok=True)

    print(f"🧠 Creating embeddings and inserting {len(documents)} documents...")

    ## Initialize embedding model 
    embedding = OpenAIEmbeddings(
        model="text-embedding-3-small",  # or "text-embedding-ada-002" for the older model
        openai_api_key=OPENAI_API_KEY
    )

    # Create or update Chroma database
    vectordb = Chroma.from_documents(
        embedding=embedding,
        documents=documents,
        persist_directory=persist_directory
    )

    vectordb.persist()
    print(f"✅ Successfully inserted {len(documents)} documents into the database at {persist_directory}.")
    return vectordb


def load_existing_db(persist_dir: str = None):
    """
    Load an existing Chroma database from disk
    
    Args:
        persist_dir (str): Optional directory path where the vector DB is stored

    Returns:
        Chroma: The loaded Chroma vector store instance.

    """
    persist_directory = persist_dir or str(VECTOR_DB_PATH)
    if not Path(persist_directory).exists():
        raise FileNotFoundError(f"No existing vector database found at {persist_directory}")
    
    embedding = OpenAIEmbeddings(
        model="text-embedding-3-small",  # or "text-embedding-ada-002" for the older model
        openai_api_key=OPENAI_API_KEY
    )

    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding
    )
    print(f"✅ Successfully loaded existing database from {persist_directory}.")
    return db

