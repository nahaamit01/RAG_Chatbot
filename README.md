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