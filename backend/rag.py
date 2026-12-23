
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.output_parsers import StrOutputParser

from backend.prompt import prompt

load_dotenv()

document_chain = None
vectorstore = None
retriever = None

SIMILARITY_THRESHOLD = 0.50

FALLBACK_RESPONSE = (
    "I couldn't find that information in the provided training manual."
)


def get_retrieval_chain():

    global vectorstore, retriever, document_chain

    if document_chain is None:

        print("Loading embeddings...")

        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5"
        )

        print("Connecting to Qdrant...")

        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name="moveos_training"
        )

        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )

        print("Loading LLM...")

        llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name=os.getenv("GROQ_MODEL"),
            temperature=0
        )

        # LCEL-based document generation chain
        document_chain = prompt | llm | StrOutputParser()

        print("RAG loaded successfully with Qdrant")

    return vectorstore, retriever, document_chain


def ask_question(question):

    vector_db, document_retriever, doc_chain = get_retrieval_chain()

    # Step 1: Retrieve documents with similarity scores
    docs_with_scores = vector_db.similarity_search_with_relevance_scores(
        question,
        k=4
    )

    print("Retrieved documents and scores:")

    for doc, score in docs_with_scores:
        print(f"Score: {score}")

    # Step 2: Filter relevant documents
    relevant_docs = [
        doc for doc, score in docs_with_scores
        if score >= SIMILARITY_THRESHOLD
    ]

    if not relevant_docs:
        return FALLBACK_RESPONSE

    # Step 3: Prepare context
    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )

    # Step 4: Generate answer
    response = doc_chain.invoke(
        {
            "input": question,
            "context": context
        }
    )

    if not response or not response.strip():
        return FALLBACK_RESPONSE

    return response
