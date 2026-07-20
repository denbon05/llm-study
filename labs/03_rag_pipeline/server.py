"""HTTP API for the workflow lab."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import chat as chat_service

app = FastAPI()


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message is empty")
    return chat_service.answer(message)
