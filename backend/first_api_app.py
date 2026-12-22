'''To run this api file: python3 -m uvicorn backend.first_api_app:app --reload'''

from fastapi import FastAPI

from backend.models import ChatRequest
from backend.models import ChatResponse

from backend.rag import ask_question


app = FastAPI(
    title="MoveOS Chatbot"
)


@app.get("/")
def home():

    return {
        "message":"MoveOS Chatbot API"
    }


@app.post(
    "/chat",
    response_model=ChatResponse
)

def chat(request: ChatRequest):

    answer = ask_question(
        request.question
    )

    return ChatResponse(
        answer=answer
    )

# To run this app: python -m uvicorn first_api_app:app --reload ..