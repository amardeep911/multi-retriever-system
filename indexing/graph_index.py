# indexing/graph_index.py

from typing import List, Dict
from langchain_core.documents import Document
import networkx as nx
from pathlib import Path
import pickle

GRAPH_PATH = Path("data/indexes/graph_index.pkl")


def build_graph_index(documents: List[Document]):
    """
    Builds a knowledge graph from entities in document metadata.
    Each entity becomes a node, and co-occurring entities form edges.
    """
    if not documents:
        raise ValueError("❌ No documents provided for building the graph index.")

    print("🧩 Building Knowledge Graph from document metadata...")

    G = nx.Graph()

    for doc in documents:
        entities: Dict[str, List[str]] = doc.metadata.get("entities", {})
        all_entities = [e for ents in entities.values() for e in ents]

        # Create nodes for each entity
        for ent in all_entities:
            if not G.has_node(ent):
                G.add_node(ent, occurrences=0)
            G.nodes[ent]["occurrences"] += 1

        # Add edges between co-occurring entities
        for i in range(len(all_entities)):
            for j in range(i + 1, len(all_entities)):
                e1, e2 = all_entities[i], all_entities[j]
                if G.has_edge(e1, e2):
                    G[e1][e2]["weight"] += 1
                else:
                    G.add_edge(e1, e2, weight=1)

    # Save graph
    Path(GRAPH_PATH.parent).mkdir(parents=True, exist_ok=True)
    with open(GRAPH_PATH, "wb") as f:
        pickle.dump(G, f)

    print(f"✅ Graph index built with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    return G


def load_graph_index():
    """
    Loads an existing graph index from disk.
    """
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"❌ No graph index found at {GRAPH_PATH}")
    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)
    print(f"📦 Loaded graph index with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    return G


def query_graph_index(entity: str, max_depth: int = 2):
    """
    Query the graph for entities related to a given entity.
    Traverses up to max_depth hops away.
    """
    G = load_graph_index()

    if entity not in G.nodes:
        print(f"⚠️ Entity '{entity}' not found in graph.")
        return []

    print(f"🔍 Exploring connections from '{entity}' (depth={max_depth})...")
    neighbors = nx.single_source_shortest_path_length(G, source=entity, cutoff=max_depth)
    related_entities = [n for n in neighbors if n != entity]

    print(f"🧠 Found {len(related_entities)} related entities: {related_entities[:10]}")
    return related_entities
