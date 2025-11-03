from typing import List
from langchain_core.documents import Document
import spacy

nlp = spacy.load("en_core_web_sm")

def extract_entities(text: str):
    """
    Extract named entities (like PERSON, ORG, GPE, DATE) from text.
    Returns a dictionary grouped by entity label.

    """
    doc = nlp(text)
    entites = {}
    for ent in doc.ents:
        label = ent.label_
        if label not in entites:
            entites[label] = []
        entites[label].append(ent.text)
    return entites


def add_metadata_tags(documents: List[Document])-> List[Document]:
    """
    Takes a list of LangChain Document objects and enriches their metadata
    with detected entities and tags.
    """

    tagged_docs = []
    for doc in documents:
        entities = extract_entities(doc.page_content)
        new_metadata = {
            **doc.metadata,
            "entities": entities,
            "num_entities": sum(len(v) for v in entities.values())
        }

        tagged_docs.append(
            Document(
                page_content=doc.page_content,
                metadata=new_metadata
            )
        )
    print(f"🏷️  Added metadata tags to {len(tagged_docs)} documents.")
    return tagged_docs