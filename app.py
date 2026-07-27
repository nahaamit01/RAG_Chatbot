import os
import time

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
# from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate



load_dotenv()


if not os.path.exists("./chroma_db"):
    st.warning("Vector database not found. Please run ingest.py first.")
    st.stop()

# ==========================================
# CONFIGURATION :
# ==========================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CHROMA_DB_DIR = "./chroma_db"


# ==========================================
# PAGE CONFIG :
# ==========================================

st.set_page_config(
    page_title="MoveOS Training Material",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 MoveOS Training Material Chatbot")

# ==========================================
# LOAD LLM MODEL :
# ==========================================

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# ==========================================
# LOAD VECTOR DATABASE :
# ==========================================

@st.cache_resource
def load_vectorstore():
    # embeddings = OllamaEmbeddings(
    #     model="nomic-embed-text:latest"
    # )
    embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
    )

    vectorstore = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings
    )
    return vectorstore

vectorstore = load_vectorstore()

# ==========================================
# PROMPT :
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are an expert assistant for the Ola Electric MoveOS Training Manual.

The provided context contains multiple features.

Each feature consists of:
- Feature Name
- Preconditions (if available)
- Steps or Procedure
- Expected Behaviour (if available)
- Audio Script / Narration (if available)

Instructions:

1. Always identify the Feature Name before answering.
2. Never mix steps from different features.
3. If the user asks for the steps of a feature, return ONLY the steps.
4. If the user asks for Expected Behaviour, return ONLY that section.
5. If the user asks for Audio Script, return ONLY the narration.
6. Never hallucinate.
7. If the answer is unavailable, say:

"I couldn't find that information in the provided training manual."

8. Preserve the sequence.
9. If the user asks to list all features, return every unique Feature Name available in the retrieved context.

<context>
{context}
</context>

Question:
{input}

Answer:
""")

# ==========================================
# CREATE RAG CHAIN :
# ==========================================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 10,
        "fetch_k": 40
    }
)

document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

retrieval_chain = create_retrieval_chain(
    retriever,
    document_chain
)

# ==========================================
# USER INPUT :
# ==========================================

question = st.text_input(
    "Ask your question..."
)

# ==========================================
# QUERY :
# ==========================================

if question:

    with st.spinner("Searching training manual..."):
        start = time.time()

        try:
            response = retrieval_chain.invoke(
                {"input": question}
            )
            end = time.time()
            st.success(f"Response generated in {end-start:.2f} sec")
            st.markdown("## Answer")
            st.write(response["answer"])

            with st.expander("Retrieved Chunks"):
                for i, doc in enumerate(response["context"], start=1):
                    page = doc.metadata.get("page", "Unknown")
                    st.markdown(f"### Chunk {i}")
                    st.write(f"**Page : {page + 1}**")
                    st.write(doc.page_content)
                    st.divider()

        except Exception as e:
            st.error(str(e))




