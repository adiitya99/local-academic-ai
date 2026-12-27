from fastapi import FastAPI
from pydantic import BaseModel

from backend.generation import generate_response
from backend.retrieval import collection


app = FastAPI(
    title="Local Academic AI",
    description="Offline AI-powered university curriculum assistant",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {
        "message": "Local Academic AI API is running."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "indexed_chunks": collection.count()
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    result = generate_response(request.question)

    return result
