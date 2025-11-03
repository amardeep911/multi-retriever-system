import streamlit as st
from ingestion.loaders.pdfLoader import load_pdf_documents
from ingestion.loaders.csvLoader import load_csv_documents
from ingestion.loaders.urlLoader import load_url_documents
from processing.chunking import chunk_documents
from processing.metadata_tagging import add_metadata_tags
from indexing.vector_index import build_vector_index
from retrievers.multi_retriever import MultiRetriever
from ranking.re_ranker import ReRanker
from query_engine.query_constructor import build_prompt
from query_engine.response_formatter import format_response
from langchain_openai import ChatOpenAI
from config.settings import OPENAI_API_KEY


# -------------------------------
# 🌐 Streamlit Page Configuration
# -------------------------------
st.set_page_config(page_title="🧠 Multi-Retriever RAG System", layout="wide")

st.title("🧩 Multi-Retriever RAG System")
st.caption("Semantic + Sentence + Graph Retrieval with Re-ranking & LLM Reasoning")

# -------------------------------
# ⚙️ Sidebar Configuration
# -------------------------------
st.sidebar.header("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "Choose LLM Model:",
    ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
)

top_k = st.sidebar.slider("Retriever top-k (per retriever):", 3, 10, 5)
top_n = st.sidebar.slider("Re-Ranker top-n:", 1, 10, 3)
temperature = st.sidebar.slider("LLM creativity (temperature):", 0.0, 1.0, 0.0)

st.sidebar.markdown("---")
st.sidebar.info("Upload a PDF, CSV, or enter URLs to analyze their content!")

# 🧹 Optional manual reset
if st.sidebar.button("🔄 Reset App"):
    st.session_state.clear()
    st.rerun()

# -------------------------------
# 📤 Upload & Preprocess Document
# -------------------------------
uploaded_file = st.file_uploader("📤 Upload your Document", type=["pdf", "csv"])
url_input = st.text_input("🌐 Or enter one or more URLs (comma-separated):")

# 🧹 If user removes file, clear previous docs & answers
if uploaded_file is None and "docs" in st.session_state:
    del st.session_state.docs
    if "query" in st.session_state:
        del st.session_state.query
    if "final_answer" in st.session_state:
        del st.session_state.final_answer

# 🧱 If new file or URL is uploaded and not processed yet
if (
    (uploaded_file or url_input)
    and ("docs" not in st.session_state
         or st.session_state.get("last_source") != (uploaded_file.name if uploaded_file else url_input))
):
    with st.spinner("🔄 Processing your input..."):
        # Clear previous query and answer
        st.session_state.query = ""
        st.session_state.final_answer = ""

        # 1️⃣ Load
        if uploaded_file and not url_input:
            file_type = uploaded_file.name.split(".")[-1].lower()
            if file_type == "pdf":
                docs = load_pdf_documents(uploaded_file)
            elif file_type == "csv":
                docs = load_csv_documents(uploaded_file)
            else:
                st.error("❌ Unsupported file type. Please upload a PDF or CSV file.")
                st.stop()

            st.session_state.last_source = uploaded_file.name

        elif url_input and not uploaded_file:
            urls = [u.strip() for u in url_input.split(",") if u.strip()]
            docs = load_url_documents(urls)
            st.session_state.last_source = url_input

        else:
            st.warning("⚠️ Please upload a file OR enter a URL (not both).")
            st.stop()

        # 2️⃣ Chunk
        docs = chunk_documents(docs)

        # 3️⃣ Add metadata
        docs = add_metadata_tags(docs)

        # 4️⃣ Build Vector Index
        with st.spinner("⚙️ Building vector index..."):
            vectordb = build_vector_index(docs)
            st.success("✅ Vector index built and saved successfully!")

        # Store in session
        st.session_state.docs = docs
        st.success(f"✅ Source processed into {len(docs)} chunks!")

# -------------------------------
# 💭 Query Input
# -------------------------------
st.markdown("---")

# 🧠 Stop execution if no document loaded
if "docs" not in st.session_state:
    st.info("👆 Upload a document or enter a URL first to start asking questions.")
    st.stop()

query = st.text_input("💭 Ask a question about your document or webpage:", key="query")

# -------------------------------
# 🔍 Retrieval, Reranking, and LLM Response
# -------------------------------
if query and st.session_state.query.strip():
    with st.spinner("🤖 Retrieving, re-ranking, and generating your answer..."):
        # 5️⃣ Multi-Retriever
        multi_retriever = MultiRetriever()
        retrieved_docs = multi_retriever.retrieve(query, documents=st.session_state.docs, k=top_k)

        # 6️⃣ Re-Rank
        re_ranker = ReRanker()
        ranked_results = re_ranker.rerank(query, retrieved_docs, top_n=top_n)
        ranked_docs = [doc for doc, _ in ranked_results]

        # 7️⃣ Build LLM prompt
        prompt = build_prompt(query, ranked_docs)

        # 8️⃣ Query LLM
        llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=OPENAI_API_KEY
        )
        response = llm.invoke(prompt)

        # 9️⃣ Format output
        final_answer = format_response(response.content, ranked_docs)

        # 🔟 Display
        st.session_state.final_answer = final_answer
        st.markdown(final_answer)

        with st.expander("🪶 View Context Chunks Used"):
            for i, doc in enumerate(ranked_docs, 1):
                st.markdown(f"**Chunk {i}:**\n\n{doc.page_content[:600]}...")
                st.caption(f"Source: {doc.metadata.get('source', 'N/A')} | Page: {doc.metadata.get('page', 'N/A')}")
elif "final_answer" in st.session_state and st.session_state.final_answer:
    # Preserve answer during Streamlit reruns
    st.markdown(st.session_state.final_answer)
else:
    st.info("👆 Upload a document, enter a URL, and then ask a question to start the RAG pipeline.")
