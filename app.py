import os
import time

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from backend.prompt import prompt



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
# GET RETRIEVAL CHAIN :
# ==========================================

@st.cache_resource(show_spinner="Loading MoveOS knowledge base...")
def get_retrieval_chain():

    st.write("Loading embeddings...")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    st.write("Embeddings loaded..")

    st.write("Loading Chroma...")

    vectorstore = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings
    )

    st.write("Chroma loaded..")

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 10,
            "fetch_k": 40
        }
    )
    st.write("Loading Groq and llm model...")

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        # model_name="llama-3.3-70b-versatile",
        model_name = os.getenv("GROQ_MODEL"),
        temperature=0
    )
    st.write("Groq and and llm model loaded..")

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )
    st.write("RAG Ready.....")

    return retrieval_chain


chain = get_retrieval_chain()

# ==========================================
# USER INPUT :
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.chat_input("Ask anything about MoveOS...")

# ==========================================
# QUERY :
# ==========================================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if question:

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching training manual..."):

                start = time.time()

                response = chain.invoke(
                    {
                        "input": question
                    }
                )

                end = time.time()

                answer = response["answer"]

                st.markdown(answer)

                st.caption(
                    f"⚡ Response generated in {end-start:.2f} sec"
                )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        with st.expander("Retrieved Chunks"):
            for i, doc in enumerate(response["context"], start=1):
                page = doc.metadata.get("page", "Unknown")
                st.markdown(f"### Chunk {i}")
                st.write(f"**Page:** {page + 1}")
                st.write(doc.page_content)
                st.divider()




