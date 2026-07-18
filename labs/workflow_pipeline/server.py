from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
def chat(req: ChatRequest):
    # TODO: search Vertex AI Search data store (custom embeddings) → LLM answer
    return {"reply": f"echo: {req.message}"}
