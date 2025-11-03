# query_engine/response_formatter.py

from typing import List
from langchain_core.documents import Document

def format_response(llm_response: str, ranked_docs: List[Document]) -> str:
    """
    Formats the LLM's raw response with a clean structure and reference list.

    Args:
        llm_response (str): The raw output text from the LLM.
        ranked_docs (List[Document]): Documents used as context.

    Returns:
        str: The formatted final answer.
    """

    formatted_answer = f"🧠 **Answer:**\n\n{llm_response.strip()}\n\n"

    if ranked_docs:
        formatted_answer += "📚 **Top References Used:**\n"
        seen_sources = set()

        for doc in ranked_docs:
            src = doc.metadata.get("source", "Unknown source")
            if src not in seen_sources:
                formatted_answer += f"- {src}\n"
                seen_sources.add(src)

    return formatted_answer
