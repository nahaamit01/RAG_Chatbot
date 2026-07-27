import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PDF_PATH = "MoveOS Training Material Transcripts.pdf"
CHROMA_DB_DIR = "./chroma_db"

print("Loading PDF...")

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

final_documents = text_splitter.split_documents(documents)

print(f"Created {len(final_documents)} chunks")


embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)
# embeddings = OllamaEmbeddings(
#     model="nomic-embed-text:latest"
# )

print("Generating embeddings...")

vectorstore = Chroma.from_documents(
    documents=final_documents,
    embedding=embeddings,
    persist_directory=CHROMA_DB_DIR
)

print("===================================")
print("Vector Database Created Successfully")
print(f"Location : {CHROMA_DB_DIR}")
print("===================================")