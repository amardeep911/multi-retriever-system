import os
from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).resolve().parent.parent /".env"
load_dotenv(dotenv_path=env_path)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
VECTOR_DB_PATH = Path(os.getenv("VECTOR_DB_PATH", "data/vector_db"))

## processing
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

SENTENCE_INDEX_PATH = Path(os.getenv("SENTENCE_INDEX_PATH", "data/indexes/sentence_index"))
GRAPH_INDEX_PATH = Path(os.getenv("GRAPH_INDEX_PATH", "data/indexes/graph_index"))