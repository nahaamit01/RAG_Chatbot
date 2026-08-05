Final Architecture:

                   User
                     │
                     ▼
            streamlit_app.py
                     │
         POST /chat (HTTP Request)
                     │
                     ▼
               FastAPI app.py
                     │
                     ▼
           ask_question(question)
                     │
                     ▼
                  rag.py
                     │
       retrieval_chain.invoke()
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
    ChromaDB                 Groq LLM


Code Architecture:

MoveOS-RAG/
│
├── backend/
│   ├── app.py              # FastAPI server
│   ├── rag.py              # RAG logic
│   ├── models.py           # Pydantic models
│   ├── prompt.py           # Prompt template
│   ├── requirements.txt
│   ├── .env
│   └── chroma_db/
│
├── frontend/
│   ├── streamlit_app.py
│   ├── requirements.txt
│   └── .env
│
├── ingest.py
├── MoveOS Training Material Transcripts.pdf
└── README.md

langchain==0.3.27

To deploy this RAG apllication add the "Start Command" in Render:

streamlit run app.py --server.port=$PORT --server.address=0.0.0.0

DOCKER Commands:

For running docker file:
docker run \
  --name moveos-rag-container \
  --env-file .env \
  -p 8501:8501 \
  moveos-rag:v1

If the container already exists, start it with:
docker start moveos-rag-container

And stop it with:
docker stop moveos-rag-container