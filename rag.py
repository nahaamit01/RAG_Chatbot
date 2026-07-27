import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
# from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from prompt import prompt

load_dotenv()

# ==========================================
# LOAD VECTOR DATABASE :
# ==========================================

# embeddings = OllamaEmbeddings(
#     model="nomic-embed-text:latest"
# )

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5")

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# ==========================================
# LOAD LLM MODEL :
# ==========================================

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)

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



def ask_question(question):

    response = retrieval_chain.invoke(
        {
            "input": question
        }
    )

    return response["answer"]
