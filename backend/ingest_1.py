
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

PDF_PATH = "MoveOS Training Material Transcripts.pdf"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "moveos_training"

print("Loading PDF...")

# 1. Load PDF
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

final_documents = text_splitter.split_documents(documents)

print(f"Created {len(final_documents)} chunks")

# 3. Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

print("Generating embeddings and storing in Qdrant...")

# 4. Store documents in Qdrant
vectorstore = QdrantVectorStore.from_documents(
    documents=final_documents,
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME,
    force_recreate=True
)

print("===================================")
print("Qdrant Vector Database Created Successfully")
print(f"Collection : {COLLECTION_NAME}")
print(f"Qdrant URL : {QDRANT_URL}")
print(f"Total Chunks : {len(final_documents)}")
print("===================================")
