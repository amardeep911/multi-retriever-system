from typing import List
from langchain_core.documents import Document

def build_prompt(query:str, ranked_docs: List[Document], max_context_char: int = 6000):
    """
    Builds a contextual prompt for the LLM using the user's query and top-ranked documents.

    Args:
        query (str): The user's question.
        ranked_docs (List[Document]): Top-ranked documents (from ReRanker).
        max_context_chars (int): Maximum number of characters to include in the context window.

    Returns:
        str: A formatted prompt ready to be passed into the LLM.
    """

    if not ranked_docs:
        raise ValueError("The ranked_docs list is empty.")
    else:
        # Concatenate top N chunks (limited by max_context_chars)
        context_chunks = []
        total_chars = 0

        for doc in ranked_docs:
            chunk = doc.page_content.strip()
            if total_chars + len(chunk) > max_context_char:
                break
            context_chunks.append(chunk)
            total_chars += len(chunk)
        
        context_text = "\n\n---\n\n".join(context_chunks)

    prompt = f"""
You are an intelligent assistant trained to answer questions based on the given context.
Use only the information present in the CONTEXT to answer accurately.
If you don't know the answer, say "I don't know based on the provided context."

CONTEXT:
{context_text}

QUESTION:
{query}

INSTRUCTIONS:
1. Provide a clear, factual, and concise answer.
2. Include references to the context if relevant (like [source]).
3. Do not make up information not found in the context.

Answer:
    """.strip()

    return prompt

